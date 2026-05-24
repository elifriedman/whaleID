"""BEATs finetuning for whale call classification."""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn import metrics
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from beats.BEATs import ALL_AUGMENTATIONS, BEATs, BEATsConfig

from .beats_dataset import BEATsWhaleDataset, BalancedBEATsWhaleDataset
from .train import get_git_hash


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
) -> None:
    """Full training loop for BEATsClassifier.

    Optimizer uses differential learning rates:
      - backbone params: lr_backbone (only used when freeze_backbone=False)
      - head params: lr_head

    Saves checkpoints when val AUC improves.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    augmentations = list(augmentations) if augmentations else []

    model = BEATsClassifier(checkpoint_path, freeze_backbone=freeze_backbone, attention_head=attention_head).to(device)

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

    best_auc = 0.0

    for epoch in range(1, epochs + 1):
        if balanced_negative:
            train_loader.dataset.resample_negatives(epoch)

        model.train()
        total_loss, total_n = 0.0, 0
        for waveforms, ys in (pbar := tqdm(train_loader, desc="training steps")):
            waveforms, ys = waveforms.to(device), ys.to(device)

            mixup_noise = None
            if "mixup" in augmentations:
                pos_mask = ys == 1
                neg_mask = ys == 0
                if pos_mask.any() and neg_mask.any():
                    neg_waveforms = waveforms[neg_mask]
                    n_pos = int(pos_mask.sum().item())
                    choice = torch.randint(0, neg_waveforms.shape[0], (n_pos,), device=device)
                    mixup_noise = torch.zeros_like(waveforms)
                    mixup_noise[pos_mask] = neg_waveforms[choice]

            optimizer.zero_grad()
            logits = model(waveforms, augmentations=augmentations, mixup_noise=mixup_noise).squeeze(1)
            loss = criterion(logits, ys)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(ys)

            total_n += len(ys)
            pbar.set_description(f"training steps: loss {loss:.3f} avg: {total_loss/total_n:.3f}")
        train_loss = total_loss / total_n

        model.eval()
        all_logits, all_labels = [], []
        with torch.no_grad():
            for waveforms, ys in tqdm(val_loader, desc="val steps"):
                waveforms = waveforms.to(device)
                logits = model(waveforms, augmentations=None, mixup_noise=None).squeeze(1)
                all_logits.append(logits.cpu().numpy())
                all_labels.append(ys.numpy())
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

        if pr_auc > best_auc:
            best_auc = pr_auc
            ckpt_dir = Path(checkpoint_dir)
            checkpoint_name = f"epoch-{epoch:03d}_PRAuC-{pr_auc:.03f}.pt"
            if wandb_run:
                checkpoint_name = f"{wandb_run.name}_{checkpoint_name}.pt"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "auc": val_auc,
                    "freeze_backbone": freeze_backbone,
                },
                ckpt_dir / checkpoint_name,
            )

    if wandb_run:
        wandb_run.summary["best_val_auc"] = best_auc
        wandb_run.finish()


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

    parser = argparse.ArgumentParser(description="BEATs training and testing")
    parser.add_argument(
        "--config",
        type=str,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to BEATs pretrained checkpoint",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Root data directory",
    )
    parser.add_argument(
        "--freeze-backbone",
        action=argparse.BooleanOptionalAction,
        help="Freeze BEATs backbone weights",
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
        "--lr-head",
        type=float,
        default=None,
        help="Learning rate for classification head",
    )
    parser.add_argument(
        "--lr-backbone",
        type=float,
        default=None,
        help="Learning rate for BEATs backbone",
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
        help="Enable/disable W&B logging (use --no-wandb to disable)",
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
        help="Run overfit test instead of training",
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
        help="Desired sample rate",
    )
    parser.add_argument(
        "--attention-head",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use attention pooling + 2-layer MLP head (dropout 0.2) instead of mean pooling + linear",
    )
    parser.add_argument(
        "--augmentations",
        type=str,
        default=None,
        help=(
            "Comma-separated list of augmentations to enable, or 'all' / 'none'. "
            f"Available: {', '.join(ALL_AUGMENTATIONS)}."
        ),
    )
    args = parser.parse_args()

    defaults = {
        "checkpoint_path": "models/BEATs_iter3_plus_AS2M.pt",
        "data_dir": "data",
        "freeze_backbone": True,
        "epochs": 20,
        "batch_size": 16,
        "lr_head": 1e-3,
        "lr_backbone": 1e-5,
        "checkpoint_dir": "checkpoints/beats",
        "wandb": True,
        "workers": 4,
        "balanced_negative": False,
        "sample_rate": 16000,
        "attention_head": False,
        "augmentations": None,
    }

    config_dict = {}
    if args.config:
        with open(args.config) as f:
            config_dict = yaml.safe_load(f) or {}

    def pick(cli_val, key):
        if cli_val is not None:
            return cli_val
        if key in config_dict:
            return config_dict[key]
        return defaults[key]

    checkpoint_path = pick(args.checkpoint, "checkpoint_path")
    data_dir = pick(args.data_dir, "data_dir")
    freeze_backbone = pick(args.freeze_backbone, "freeze_backbone")
    epochs = pick(args.epochs, "epochs")
    batch_size = pick(args.batch_size, "batch_size")
    lr_head = pick(args.lr_head, "lr_head")
    lr_backbone = pick(args.lr_backbone, "lr_backbone")
    checkpoint_dir = pick(args.checkpoint_dir, "checkpoint_dir")
    wandb_enabled = pick(args.wandb, "wandb")
    workers = pick(args.workers, "workers")
    balanced_negative = pick(args.balanced_negative, "balanced_negative")
    sample_rate = pick(args.sample_rate, "sample_rate")
    attention_head = pick(args.attention_head, "attention_head")
    augmentations = parse_augmentations(pick(args.augmentations, "augmentations"))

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
