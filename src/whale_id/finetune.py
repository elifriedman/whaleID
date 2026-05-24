"""BEATs finetuning for whale call classification."""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn import metrics
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18
from tqdm import tqdm
import subprocess

sys.path.insert(0, str(Path(__file__).parent.parent))
from beats.BEATs import ALL_AUGMENTATIONS, BEATs, BEATsConfig

from .beats_dataset import BEATsWhaleDataset, BalancedBEATsWhaleDataset
from .preprocess import SpectrogramConfig, load_audio, compute_spectrogram, parse_label, cache_path

def get_git_hash() -> str:
    """Get short git hash of current commit.

    Returns:
        Short git hash, or "unknown" if not in a git repo
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def parse_augmentations(aug_arg) -> list[str]:
    """Resolve --augmentations CLI/config value into a concrete list.

    Accepts None / "" / "none" -> [], "all" -> all augmentations,
    a comma-separated string, or a list (from YAML). "all" as a list
    element also expands to every augmentation.
    """
    if aug_arg is None:
        return []
    if isinstance(aug_arg, str):
        s = aug_arg.strip().lower()
        if s in ("", "none"):
            return []
        if s == "all":
            return list(ALL_AUGMENTATIONS)
        items = [a.strip() for a in aug_arg.split(",") if a.strip()]
    else:
        items = list(aug_arg)
    if any(str(x).lower() == "all" for x in items):
        return list(ALL_AUGMENTATIONS)
    for a in items:
        if a not in ALL_AUGMENTATIONS:
            raise ValueError(
                f"Unknown augmentation: {a!r}. Valid: {list(ALL_AUGMENTATIONS)} or 'all'"
            )
    return items


class AttentionPoolHead(nn.Module):
    """Attention pooling over time + 2-layer MLP with dropout."""

    def __init__(self, emb_dim: int, dropout: float = 0.2):
        super().__init__()
        self.attn = nn.Linear(emb_dim, 1)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D] -> logits: [B, 1]
        weights = self.attn(x).softmax(dim=1)
        pooled = (x * weights).sum(dim=1)
        return self.mlp(pooled)


class BEATsClassifier(nn.Module):
    """BEATs backbone + binary classification head.

    Args:
        checkpoint_path: Path to BEATs pretrained .pt file.
            File format: {'cfg': dict, 'model': state_dict}
        freeze_backbone: If True, backbone weights are frozen
            (requires_grad=False). Head is always trainable.
        attention_head: If True, use attention pooling over time + 2-layer
            MLP with dropout 0.2 instead of mean pooling + single linear.

    Forward:
        Input:  waveform [B, 32000], float32, 16kHz
        Output: logits [B, 1] (NOT probabilities; use sigmoid for inference)
    """

    def __init__(self, checkpoint_path: str | Path, freeze_backbone: bool = False, attention_head: bool = False):
        super().__init__()
        checkpoint_path = Path(checkpoint_path)
        ckpt = torch.load(checkpoint_path, weights_only=False, map_location="cpu")
        cfg = BEATsConfig(ckpt["cfg"])
        cfg.finetuned_model = False

        self.backbone = BEATs(cfg)
        self.backbone.load_state_dict(ckpt["model"])

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

        self.freeze_backbone = freeze_backbone
        self.attention_head = attention_head
        if attention_head:
            self.head = AttentionPoolHead(cfg.encoder_embed_dim)
        else:
            self.head = nn.Linear(cfg.encoder_embed_dim, 1)

    def forward(
        self,
        waveform: torch.Tensor,
        augmentations: list[str] | None = None,
        mixup_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            waveform: [B, 32000] float32 tensor at 16kHz
            augmentations: optional list of augmentations forwarded to BEATs.preprocess
            mixup_noise: [B, 32000] background noise for the "mixup" augmentation
        Returns:
            logits: [B, 1]
        """
        if self.freeze_backbone:
            self.backbone.eval()
            with torch.no_grad():
                x, _ = self.backbone.extract_features(
                    waveform,
                    padding_mask=None,
                    augmentations=augmentations,
                    mixup_noise=mixup_noise,
                )
        else:
            x, _ = self.backbone.extract_features(
                waveform,
                padding_mask=None,
                augmentations=augmentations,
                mixup_noise=mixup_noise,
            )
        if self.attention_head:
            return self.head(x)
        return self.head(x.mean(dim=1))


class CNNClassifier(nn.Module):
    """ResNet18-based spectrogram classifier.

    Args:
        pretrained: If True, load pretrained ImageNet weights
        freeze_backbone: If True, freeze backbone weights
    """

    def __init__(self, pretrained: bool = True, freeze_backbone: bool = False):
        super().__init__()
        self.backbone = resnet18(pretrained=pretrained)
        self.backbone.fc = nn.Linear(512, 1)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            for p in self.backbone.fc.parameters():
                p.requires_grad_(True)

    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        """
        Args:
            spectrogram: [B, 1, H, W] spectrogram tensor (single channel)
        Returns:
            logits: [B, 1]
        """
        return self.backbone(spectrogram)


class SpectrogramWhaleDataset(Dataset):
    """Dataset that loads audio files and converts them to spectrograms on-the-fly."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        spectrogram_config: SpectrogramConfig | None = None,
        cache_dir: str | Path | None = None,
    ):
        """
        Args:
            data_dir: Root data directory containing {train,val,test}2/ folders
            split: 'train', 'val', or 'test'
            spectrogram_config: SpectrogramConfig for spectrogram generation
            cache_dir: Optional directory to cache computed spectrograms
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.spectrogram_config = spectrogram_config or SpectrogramConfig()
        self.cache_dir = Path(cache_dir) if cache_dir else None

        split_dir = self.data_dir / f"{split}2"
        if not split_dir.exists():
            raise ValueError(f"Data directory not found: {split_dir}")

        self.audio_files = sorted(split_dir.glob("*.aif"))
        if not self.audio_files:
            raise ValueError(f"No .aif files found in {split_dir}")

    def __len__(self) -> int:
        return len(self.audio_files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """Returns (spectrogram, label) where label is 0/1 or -1 for unlabeled."""
        audio_path = self.audio_files[idx]
        label = parse_label(audio_path)
        if label is None:
            label = -1

        spec = self._load_or_compute_spectrogram(audio_path)
        spec_tensor = torch.from_numpy(spec).float()
        spec_tensor = spec_tensor.unsqueeze(0)
        spec_tensor = spec_tensor.repeat(3, 1, 1)

        return spec_tensor, label

    def _load_or_compute_spectrogram(self, audio_path: Path) -> np.ndarray:
        """Load spectrogram from cache or compute and optionally cache it."""
        if self.cache_dir:
            cache_file = cache_path(audio_path, self.spectrogram_config, self.cache_dir)
            if cache_file.exists():
                return np.load(cache_file)

        audio = load_audio(audio_path)
        spec = compute_spectrogram(audio, self.spectrogram_config)

        if self.cache_dir:
            cache_file = cache_path(audio_path, self.spectrogram_config, self.cache_dir)
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_file, spec)

        return spec


class BalancedSpectrogramWhaleDataset(SpectrogramWhaleDataset):
    """Spectrogram dataset with balanced negative sampling.

    Re-samples negative examples each epoch to balance class distribution.
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        spectrogram_config: SpectrogramConfig | None = None,
        cache_dir: str | Path | None = None,
    ):
        super().__init__(data_dir, split, spectrogram_config, cache_dir)
        self._split_by_label()

    def _split_by_label(self):
        """Separate files by label."""
        self.pos_files = []
        self.neg_files = []
        for audio_path in self.audio_files:
            label = parse_label(audio_path)
            if label == 1:
                self.pos_files.append(audio_path)
            elif label == 0:
                self.neg_files.append(audio_path)

    def resample_negatives(self, epoch: int):
        """Re-sample negative examples to balance positive examples.

        Uses numpy's random seed based on epoch for determinism within epoch.
        """
        rng = np.random.RandomState(epoch)
        sampled_neg = rng.choice(self.neg_files, size=len(self.pos_files), replace=True)
        self.audio_files = self.pos_files + list(sampled_neg)


def collate_spectrograms(batch):
    """Collate function for variable-length spectrograms.

    Pads all spectrograms to the max time dimension in the batch.
    """
    specs, labels = zip(*batch)
    max_time = max(s.shape[-1] for s in specs)

    padded_specs = []
    for spec in specs:
        if spec.shape[-1] < max_time:
            pad_amount = max_time - spec.shape[-1]
            spec = torch.nn.functional.pad(spec, (0, pad_amount))
        padded_specs.append(spec)

    label_list = [l.float() if isinstance(l, torch.Tensor) else torch.tensor(float(l), dtype=torch.float32) for l in labels]
    return torch.stack(padded_specs), torch.stack(label_list)


def build_cnn_dataloaders(
    data_dir: str | Path,
    batch_size: int,
    workers: int,
    spectrogram_config: SpectrogramConfig | None = None,
    cache_dir: str | Path | None = None,
    balanced_negative: bool = False,
) -> tuple[DataLoader, DataLoader, float]:
    """Build DataLoaders for CNN training on spectrograms.

    Args:
        data_dir: Root data directory
        batch_size: Batch size for training
        workers: Number of data loading workers
        spectrogram_config: SpectrogramConfig for spectrogram generation
        cache_dir: Optional directory to cache computed spectrograms
        balanced_negative: If True, use balanced sampling with re-randomized
            negatives each epoch (shuffle=False, uses dataset's resample_negatives)

    Returns:
        Tuple of (train_loader, val_loader, pos_weight)
    """
    if balanced_negative:
        train_ds = BalancedSpectrogramWhaleDataset(
            data_dir=data_dir,
            split="train",
            spectrogram_config=spectrogram_config,
            cache_dir=cache_dir,
        )
        train_shuffle = False
        pos_weight = 1.0
    else:
        train_ds = SpectrogramWhaleDataset(
            data_dir=data_dir,
            split="train",
            spectrogram_config=spectrogram_config,
            cache_dir=cache_dir,
        )
        train_shuffle = True
        pos_count = sum(1 for _, label in train_ds if label == 1)
        neg_count = sum(1 for _, label in train_ds if label == 0)
        pos_weight = neg_count / max(pos_count, 1)

    val_ds = SpectrogramWhaleDataset(
        data_dir=data_dir,
        split="val",
        spectrogram_config=spectrogram_config,
        cache_dir=cache_dir,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=train_shuffle,
        num_workers=workers,
        pin_memory=True,
        collate_fn=collate_spectrograms,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        collate_fn=collate_spectrograms,
    )
    return train_loader, val_loader, pos_weight


def build_beats_dataloaders(
    data_dir: str | Path,
    batch_size: int,
    workers: int,
    balanced_negative: bool = False,
    sample_rate: int = 16000,
) -> tuple[DataLoader, DataLoader, float]:
    """Build BEATs-compatible DataLoaders from data_dir/{train,val}2/*.aif.

    Args:
        data_dir: Root data directory
        batch_size: Batch size for training
        workers: Number of data loading workers
        balanced_negative: If True, use balanced sampling with re-randomized
            negatives each epoch (shuffle=False, uses dataset's resample_negatives)
    """
    if balanced_negative:
        train_ds = BalancedBEATsWhaleDataset(data_dir=data_dir, split="train", sr=sample_rate)
        train_shuffle = False
        pos_weight = 1.0
    else:
        train_ds = BEATsWhaleDataset(data_dir=data_dir, split="train", sr=sample_rate)
        train_shuffle = True
        pos_weight = train_ds.pos_weight

    val_ds = BEATsWhaleDataset(data_dir=data_dir, split="val", sr=sample_rate)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=train_shuffle,
        num_workers=workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    return train_loader, val_loader, pos_weight


def train_generic(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    *,
    epochs: int = 20,
    checkpoint_dir: str = "checkpoints",
    wandb_run=None,
    metric_key: str = "val_pr_auc",
    forward_fn=None,
    pre_epoch_fn=None,
) -> float:
    """Generic training loop for binary classification models.

    Args:
        model: PyTorch model to train
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        optimizer: Optimizer for training
        criterion: Loss criterion
        epochs: Number of training epochs
        checkpoint_dir: Directory to save checkpoints
        wandb_run: Optional wandb run for logging
        metric_key: Metric key to track for best checkpoint (default: val_pr_auc)
        forward_fn: Optional function(model, batch) -> logits for model-specific forward passes.
                   If None, assumes batch is (x, y) and calls model(x).squeeze(1)
        pre_epoch_fn: Optional function(epoch) called at the start of each epoch
                     (e.g., for resampling)

    Returns:
        Best metric value achieved during training
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    best_metric = 0.0

    for epoch in range(1, epochs + 1):
        if pre_epoch_fn:
            pre_epoch_fn(epoch)

        model.train()
        total_loss, total_n = 0.0, 0
        for batch in (pbar := tqdm(train_loader, desc="training steps")):
            if isinstance(batch, (list, tuple)) and len(batch) == 2:
                x, y = batch
                x, y = x.to(device), y.to(device)
            else:
                raise ValueError("Batch must be (x, y) tuple")

            optimizer.zero_grad()
            if forward_fn:
                logits = forward_fn(model, x, y, device)
            else:
                logits = model(x).squeeze(1)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)

            total_n += len(y)
            pbar.set_description(f"training steps: loss {loss:.3f} avg: {total_loss/total_n:.3f}")
        train_loss = total_loss / total_n

        model.eval()
        all_logits, all_labels = [], []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="val steps"):
                if isinstance(batch, (list, tuple)) and len(batch) == 2:
                    x, y = batch
                    x = x.to(device)
                else:
                    raise ValueError("Batch must be (x, y) tuple")

                if forward_fn:
                    logits = forward_fn(model, x, y, device, is_eval=True)
                else:
                    logits = model(x).squeeze(1)
                all_logits.append(logits.cpu().numpy())
                all_labels.append(y.numpy())
        logits_np = np.concatenate(all_logits)
        labels_np = np.concatenate(all_labels)
        mask = labels_np >= 0
        preds = 1.0 / (1.0 + np.exp(-logits_np))

        # ROC AUC
        fpr, tpr, _ = metrics.roc_curve(labels_np[mask], preds[mask], pos_label=1)
        val_auc = metrics.auc(fpr, tpr)

        # PR AUC
        precision_curve, recall_curve, _ = metrics.precision_recall_curve(labels_np[mask], preds[mask], pos_label=1)
        pr_auc = metrics.auc(recall_curve, precision_curve)

        # Binary predictions (threshold=0.5)
        binary_preds = (preds >= 0.5).astype(int)

        # Precision, Recall
        val_precision = metrics.precision_score(labels_np[mask], binary_preds[mask], zero_division=0)
        val_recall = metrics.recall_score(labels_np[mask], binary_preds[mask], zero_division=0)

        # Confusion matrix (unnormalized)
        cm = metrics.confusion_matrix(labels_np[mask], binary_preds[mask])

        print(f"Epoch {epoch:3d} | loss: {train_loss:.4f} | val AUC: {val_auc:.4f} | PR AUC: {pr_auc:.4f} | Precision: {val_precision:.4f} | Recall: {val_recall:.4f}")

        if wandb_run:
            import wandb
            preds_format = np.stack([1 - preds, preds], axis=1)
            confusion_plot = wandb.plot.confusion_matrix(probs=preds_format, y_true=labels_np, class_names=["background", "whale"], title="Val Confusion Matrix")
            wandb_run.log({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_auc": val_auc,
                "val_pr_auc": pr_auc,
                "val_precision": val_precision,
                "val_recall": val_recall,
                "val_confusion_matrix": cm.tolist(),
                "val_confusion_plot": confusion_plot,
            })

        metric_value = pr_auc if metric_key == "val_pr_auc" else val_auc
        if metric_value > best_metric:
            best_metric = metric_value
            ckpt_dir = Path(checkpoint_dir)
            checkpoint_name = f"epoch-{epoch:03d}_{metric_key}-{metric_value:.03f}.pt"
            if wandb_run:
                checkpoint_name = f"{wandb_run.name}_{checkpoint_name}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_auc": val_auc,
                    "val_pr_auc": pr_auc,
                },
                ckpt_dir / checkpoint_name,
            )

    if wandb_run:
        wandb_run.summary[f"best_{metric_key}"] = best_metric
        wandb_run.finish()

    return best_metric


def train_beats(
    checkpoint_path: str | Path,
    data_dir: str | Path,
    *,
    freeze_backbone: bool = False,
    epochs: int = 20,
    batch_size: int = 16,
    lr_head: float = 1e-3,
    lr_backbone: float = 1e-5,
    checkpoint_dir: str = "checkpoints/beats",
    no_wandb: bool = False,
    workers: int = 4,
    balanced_negative: bool = False,
    sample_rate: int = 16000,
    attention_head: bool = False,
    augmentations: list[str] | None = None,
) -> float:
    """Full training loop for BEATsClassifier.

    Optimizer uses differential learning rates:
      - backbone params: lr_backbone (only used when freeze_backbone=False)
      - head params: lr_head

    Saves checkpoints when val PR AUC improves.

    Returns:
        Best PR AUC achieved during training
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    augmentations = list(augmentations) if augmentations else []

    model = BEATsClassifier(checkpoint_path, freeze_backbone=freeze_backbone, attention_head=attention_head)

    if freeze_backbone:
        optimizer = Adam(model.head.parameters(), lr=lr_head)
    else:
        optimizer = Adam(
            [
                {"params": model.backbone.parameters(), "lr": lr_backbone},
                {"params": model.head.parameters(), "lr": lr_head},
            ]
        )

    train_loader, val_loader, pos_weight = build_beats_dataloaders(data_dir, batch_size, workers, balanced_negative=balanced_negative, sample_rate=sample_rate)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight).to(device))

    wandb_run = None
    if not no_wandb:
        try:
            import wandb

            wandb_run: wandb.Run | None = wandb.init(
                project="whale-id",
                config={
                    "model": "beats",
                    "checkpoint_path": checkpoint_path,
                    "freeze_backbone": freeze_backbone,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "lr_head": lr_head,
                    "lr_backbone": lr_backbone,
                    "pos_weight": pos_weight,
                    "balanced_negative": balanced_negative,
                    "attention_head": attention_head,
                    "augmentations": list(augmentations),
                    **{f"aug_{name}": (name in augmentations) for name in ALL_AUGMENTATIONS},
                    "git_hash": get_git_hash(),
                    "device": str(device),
                },
            )
        except ImportError:
            pass

    def forward_beats(model, waveforms, ys, device, is_eval=False):
        """BEATs-specific forward pass with augmentations."""
        mixup_noise = None
        if not is_eval and "mixup" in augmentations:
            pos_mask = ys == 1
            neg_mask = ys == 0
            if pos_mask.any() and neg_mask.any():
                neg_waveforms = waveforms[neg_mask]
                n_pos = int(pos_mask.sum().item())
                choice = torch.randint(0, neg_waveforms.shape[0], (n_pos,), device=device)
                mixup_noise = torch.zeros_like(waveforms)
                mixup_noise[pos_mask] = neg_waveforms[choice]

        return model(waveforms, augmentations=augmentations if not is_eval else None, mixup_noise=mixup_noise).squeeze(1)

    def pre_epoch_beats(epoch):
        """Resample negatives for balanced sampling."""
        if balanced_negative:
            train_loader.dataset.resample_negatives(epoch)

    return train_generic(
        model,
        train_loader,
        val_loader,
        optimizer,
        criterion,
        epochs=epochs,
        checkpoint_dir=checkpoint_dir,
        wandb_run=wandb_run,
        metric_key="val_pr_auc",
        forward_fn=forward_beats,
        pre_epoch_fn=pre_epoch_beats,
    )


def train_cnn(
    data_dir: str | Path,
    *,
    freeze_backbone: bool = False,
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-3,
    checkpoint_dir: str = "checkpoints/cnn",
    no_wandb: bool = False,
    workers: int = 4,
    spectrogram_config: SpectrogramConfig | None = None,
    cache_dir: str | Path | None = None,
    balanced_negative: bool = False,
) -> float:
    """Full training loop for CNN (ResNet18) on spectrograms.

    Args:
        data_dir: Root data directory
        freeze_backbone: If True, freeze ResNet18 backbone weights
        epochs: Number of training epochs
        batch_size: Batch size for training
        lr: Learning rate for all trainable parameters
        checkpoint_dir: Directory to save checkpoints
        no_wandb: If True, disable W&B logging
        workers: Number of data loading workers
        spectrogram_config: Configuration for spectrogram generation
        cache_dir: Optional directory to cache computed spectrograms
        balanced_negative: If True, use balanced sampling with re-randomized
            negatives each epoch (shuffle=False, uses dataset's resample_negatives)

    Returns:
        Best PR AUC achieved during training
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    spectrogram_config = spectrogram_config or SpectrogramConfig()
    model = CNNClassifier(pretrained=True, freeze_backbone=freeze_backbone)

    if freeze_backbone:
        trainable_params = model.backbone.fc.parameters()
    else:
        trainable_params = model.parameters()

    optimizer = Adam(trainable_params, lr=lr)

    train_loader, val_loader, pos_weight = build_cnn_dataloaders(
        data_dir,
        batch_size,
        workers,
        spectrogram_config=spectrogram_config,
        cache_dir=cache_dir,
        balanced_negative=balanced_negative,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight).to(device))

    wandb_run = None
    if not no_wandb:
        try:
            import wandb

            wandb_run: wandb.Run | None = wandb.init(
                project="whale-id",
                config={
                    "model": "cnn_resnet18",
                    "freeze_backbone": freeze_backbone,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "lr": lr,
                    "pos_weight": pos_weight,
                    "balanced_negative": balanced_negative,
                    "spectrogram_type": spectrogram_config.type,
                    "sample_rate": spectrogram_config.sample_rate,
                    "n_mels": spectrogram_config.n_mels,
                    "git_hash": get_git_hash(),
                    "device": str(device),
                },
            )
        except ImportError:
            pass

    def pre_epoch_cnn(epoch):
        """Resample negatives for balanced sampling."""
        if balanced_negative:
            train_loader.dataset.resample_negatives(epoch)

    return train_generic(
        model,
        train_loader,
        val_loader,
        optimizer,
        criterion,
        epochs=epochs,
        checkpoint_dir=checkpoint_dir,
        wandb_run=wandb_run,
        metric_key="val_pr_auc",
        pre_epoch_fn=pre_epoch_cnn,
    )


def overfit_test(
    checkpoint_path: str | Path,
    data_dir: str | Path,
    *,
    n_epochs: int = 200,
    lr: float = 1e-2,
    target_loss: float = 0.01,
) -> bool:
    """Verify implementation by overfitting 4 examples (2 pos + 2 neg).

    Uses frozen backbone for speed and determinism. Passes if loss drops
    below target_loss within n_epochs.

    Returns:
        True if overfit succeeded, False otherwise.
    """
    data_dir = Path(data_dir)
    pos_files = sorted((data_dir / "train2").glob("*_1.aif"))[:2]
    neg_files = sorted((data_dir / "train2").glob("*_0.aif"))[:2]
    files = pos_files + neg_files

    if len(pos_files) < 2 or len(neg_files) < 2:
        raise ValueError(f"Need >=2 pos and >=2 neg files in {data_dir}/train2/")

    print("Overfit test files:")
    for f in files:
        print(f"  {f.name}")

    dataset = BEATsWhaleDataset(files=files)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)

    model = BEATsClassifier(checkpoint_path, freeze_backbone=True)
    model.train()

    optimizer = Adam(model.head.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    device = torch.device("cpu")
    model = model.to(device)

    waveforms, labels = next(iter(loader))
    waveforms, labels = waveforms.to(device), labels.to(device)

    for epoch in range(1, n_epochs + 1):
        optimizer.zero_grad()
        logits = model(waveforms).squeeze(1)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        if epoch % 25 == 0 or loss.item() < target_loss:
            probs = torch.sigmoid(logits.detach())
            prob_strs = ", ".join(f"{p:.3f}" for p in probs.tolist())
            print(f"  Epoch {epoch:4d} | loss={loss.item():.5f} | probs=[{prob_strs}]")

        if loss.item() < target_loss:
            print(f"PASSED: Overfit test converged at epoch {epoch}")
            return True

    print(f"FAILED: Loss {loss.item():.5f} > target {target_loss} after {n_epochs} epochs")
    return False


if __name__ == "__main__":
    import argparse

    import yaml

    parser = argparse.ArgumentParser(description="Train whale call classification models")
    parser.add_argument(
        "--model",
        type=str,
        choices=["beats", "cnn"],
        default="beats",
        help="Model architecture to train",
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to BEATs pretrained checkpoint (BEATs model only)",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Root data directory",
    )
    parser.add_argument(
        "--freeze-backbone",
        action=argparse.BooleanOptionalAction,
        help="Freeze backbone weights",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size for training",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (CNN only)",
    )
    parser.add_argument(
        "--lr-head",
        type=float,
        default=None,
        help="Learning rate for classification head (BEATs only)",
    )
    parser.add_argument(
        "--lr-backbone",
        type=float,
        default=None,
        help="Learning rate for backbone (BEATs only)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Directory to save model checkpoints",
    )
    parser.add_argument(
        "--wandb",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable W&B logging",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of data loading workers",
    )
    parser.add_argument(
        "--overfit",
        action="store_true",
        help="Run overfit test instead of training (BEATs only)",
    )
    parser.add_argument(
        "--balanced-negative",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use balanced sampling with re-randomized negatives each epoch",
    )
    parser.add_argument(
        "--sample-rate",
        default=None,
        type=int,
        help="Desired sample rate (BEATs only)",
    )
    parser.add_argument(
        "--attention-head",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use attention pooling head (BEATs only)",
    )
    parser.add_argument(
        "--augmentations",
        type=str,
        default=None,
        help="Comma-separated augmentations or 'all'/'none' (BEATs only)",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Directory to cache spectrograms (CNN only)",
    )
    args = parser.parse_args()

    config_dict = {}
    if args.config:
        with open(args.config) as f:
            config_dict = yaml.safe_load(f) or {}

    def pick(cli_val, key, default):
        if cli_val is not None:
            return cli_val
        if key in config_dict:
            return config_dict[key]
        return default

    data_dir = pick(args.data_dir, "data_dir", "data")
    freeze_backbone = pick(args.freeze_backbone, "freeze_backbone", True if args.model == "beats" else False)
    epochs = pick(args.epochs, "epochs", 20)
    batch_size = pick(args.batch_size, "batch_size", 16)
    wandb_enabled = pick(args.wandb, "wandb", True)
    workers = pick(args.workers, "workers", 4)

    if args.model == "beats":
        defaults = {
            "checkpoint_path": "models/BEATs_iter3_plus_AS2M.pt",
            "lr_head": 1e-3,
            "lr_backbone": 1e-5,
            "checkpoint_dir": "checkpoints/beats",
            "balanced_negative": False,
            "sample_rate": 16000,
            "attention_head": False,
            "augmentations": None,
        }
        checkpoint_path = pick(args.checkpoint, "checkpoint_path", defaults["checkpoint_path"])
        lr_head = pick(args.lr_head, "lr_head", defaults["lr_head"])
        lr_backbone = pick(args.lr_backbone, "lr_backbone", defaults["lr_backbone"])
        checkpoint_dir = pick(args.checkpoint_dir, "checkpoint_dir", defaults["checkpoint_dir"])
        balanced_negative = pick(args.balanced_negative, "balanced_negative", defaults["balanced_negative"])
        sample_rate = pick(args.sample_rate, "sample_rate", defaults["sample_rate"])
        attention_head = pick(args.attention_head, "attention_head", defaults["attention_head"])
        augmentations = parse_augmentations(pick(args.augmentations, "augmentations", defaults["augmentations"]))

        if args.overfit:
            success = overfit_test(checkpoint_path, data_dir)
            raise SystemExit(0 if success else 1)
        else:
            train_beats(
                checkpoint_path=checkpoint_path,
                data_dir=data_dir,
                freeze_backbone=freeze_backbone,
                epochs=epochs,
                batch_size=batch_size,
                lr_head=lr_head,
                lr_backbone=lr_backbone,
                checkpoint_dir=checkpoint_dir,
                no_wandb=not wandb_enabled,
                workers=workers,
                balanced_negative=balanced_negative,
                sample_rate=sample_rate,
                attention_head=attention_head,
                augmentations=augmentations,
            )
    else:
        defaults = {
            "lr": 1e-3,
            "checkpoint_dir": "checkpoints/cnn",
            "balanced_negative": False,
        }
        lr = pick(args.lr, "lr", defaults["lr"])
        checkpoint_dir = pick(args.checkpoint_dir, "checkpoint_dir", defaults["checkpoint_dir"])
        balanced_negative = pick(args.balanced_negative, "balanced_negative", defaults["balanced_negative"])
        cache_dir = args.cache_dir or config_dict.get("cache_dir")

        spec_config = SpectrogramConfig()
        if "spectrogram" in config_dict:
            spec_dict = config_dict["spectrogram"]
            for key in ["type", "sample_rate", "n_fft", "hop_length", "n_mels", "fmin", "fmax"]:
                if key in spec_dict:
                    setattr(spec_config, key, spec_dict[key])

        train_cnn(
            data_dir=data_dir,
            freeze_backbone=freeze_backbone,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            checkpoint_dir=checkpoint_dir,
            no_wandb=not wandb_enabled,
            workers=workers,
            spectrogram_config=spec_config,
            cache_dir=cache_dir,
            balanced_negative=balanced_negative,
        )
