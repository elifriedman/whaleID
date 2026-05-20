"""Training script with pluggable model selection and wandb tracking."""
import argparse
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn import metrics
from torch.optim import Adam
from torch.utils.data import DataLoader

from .dataset import WhaleDataset
from .preprocess import SpectrogramConfig


MODEL_REGISTRY: dict[str, type[nn.Module]] = {}


def register_model(name: str):
    """Decorator to register a model in the registry."""
    def decorator(cls: type[nn.Module]) -> type[nn.Module]:
        MODEL_REGISTRY[name] = cls
        return cls
    return decorator


@register_model("cnn")
class CNNClassifier(nn.Module):
    """Stub CNN classifier for whale call detection.

    Replace the body with a real convolutional architecture.
    Input shape: [B, 1, height, width] (grayscale spectrogram)
    Output shape: [B, 1] (logit for binary classification)
    """

    def __init__(self, input_shape: tuple[int, int, int], **kwargs):
        super().__init__()
        _, height, width = input_shape
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(height * width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.flatten(x))


@register_model("resnet")
class ResNetClassifier(nn.Module):
    """Stub ResNet classifier for whale call detection.

    Replace the body with a real ResNet backbone + classification head.
    Input shape: [B, 1, height, width] (grayscale spectrogram)
    Output shape: [B, 1] (logit for binary classification)
    """

    def __init__(self, input_shape: tuple[int, int, int], **kwargs):
        super().__init__()
        _, height, width = input_shape
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(height * width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.flatten(x))


@dataclass
class TrainConfig:
    """Configuration for training."""

    model: str = "cnn"
    epochs: int = 10
    batch_size: int = 32
    lr: float = 1e-3
    data_dir: str = "data"
    cache_dir: str = "cache/spectrograms"
    checkpoint_dir: str = "checkpoints"
    workers: int = 4
    no_wandb: bool = False
    spectrogram: SpectrogramConfig = field(default_factory=SpectrogramConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "TrainConfig":
        """Load config from YAML file.

        Args:
            path: Path to YAML config file

        Returns:
            TrainConfig instance
        """
        try:
            import yaml
        except ImportError:
            raise ImportError("PyYAML required for config file support")

        with open(path) as f:
            data = yaml.safe_load(f) or {}

        spec_data = data.pop("spectrogram", {})
        spec_config = SpectrogramConfig(**spec_data) if spec_data else SpectrogramConfig()

        return cls(spectrogram=spec_config, **data)


def build_dataloaders(
    config: TrainConfig,
) -> tuple[DataLoader, DataLoader, float]:
    """Build train and validation DataLoaders.

    Args:
        config: TrainConfig with data_dir, batch_size, workers, and spectrogram config

    Returns:
        Tuple of (train_loader, val_loader, pos_weight)
    """
    train_dataset = WhaleDataset(
        data_dir=config.data_dir,
        split="train",
        config=config.spectrogram,
        cache_dir=config.cache_dir,
    )

    val_dataset = WhaleDataset(
        data_dir=config.data_dir,
        split="val",
        config=config.spectrogram,
        cache_dir=config.cache_dir,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.workers,
    )

    pos_weight = train_dataset.pos_weight

    return train_loader, val_loader, pos_weight


def build_model(config: TrainConfig, input_shape: tuple[int, int, int]) -> nn.Module:
    """Build a model from the registry.

    Args:
        config: TrainConfig with model name
        input_shape: Shape of input tensor (channels, height, width)

    Returns:
        Instantiated model

    Raises:
        ValueError: If model name not in registry
    """
    if config.model not in MODEL_REGISTRY:
        available = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(
            f"Unknown model '{config.model}'. Available: {available}"
        )

    model_class = MODEL_REGISTRY[config.model]
    return model_class(input_shape)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Train for one epoch.

    Args:
        model: Neural network model
        loader: Training DataLoader
        optimizer: Optimizer instance
        criterion: Loss function
        device: torch device

    Returns:
        Mean loss over the epoch
    """
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits.squeeze(1), batch_y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(batch_y)
        total_samples += len(batch_y)

    return total_loss / total_samples if total_samples > 0 else 0.0


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, np.ndarray]:
    """Evaluate model on a dataset and compute AUC.

    Args:
        model: Neural network model
        loader: Validation DataLoader
        device: torch device

    Returns:
        Tuple of (auc, predictions)
    """
    model.eval()
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            logits = model(batch_x)
            all_logits.append(logits.squeeze(1).cpu().numpy())
            all_labels.append(batch_y.numpy())

    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels)

    mask = labels >= 0
    if np.sum(mask) == 0:
        return 0.0, logits

    preds = 1.0 / (1.0 + np.exp(-logits))

    fpr, tpr, _ = metrics.roc_curve(labels[mask], preds[mask], pos_label=1)
    auc = metrics.auc(fpr, tpr)

    return auc, preds


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    auc: float,
    config: TrainConfig,
    checkpoint_dir: str,
) -> Path:
    """Save training checkpoint.

    Args:
        model: Neural network model
        optimizer: Optimizer instance
        epoch: Current epoch number
        auc: Validation AUC
        config: TrainConfig
        checkpoint_dir: Directory to save checkpoint

    Returns:
        Path to saved checkpoint
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "auc": auc,
        "config": asdict(config),
    }

    path = checkpoint_dir / f"checkpoint_epoch_{epoch:03d}.pt"
    torch.save(state, path)
    return path


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> tuple[int, float]:
    """Load training checkpoint.

    Args:
        path: Path to checkpoint
        model: Neural network model to load state into
        optimizer: Optional optimizer to load state into

    Returns:
        Tuple of (epoch, auc)
    """
    state = torch.load(path, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    return state["epoch"], state["auc"]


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


def main(config: TrainConfig):
    """Run training.

    Args:
        config: TrainConfig instance
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    wandb_run = None
    if not config.no_wandb:
        try:
            import wandb

            git_hash = get_git_hash()
            wandb_run = wandb.init(
                project="whale-id",
                config={
                    **asdict(config),
                    "git_hash": git_hash,
                    "device": str(device),
                },
            )
            print(f"wandb run: {wandb_run.url}")
        except ImportError:
            print("wandb not installed, skipping experiment tracking")

    train_loader, val_loader, pos_weight = build_dataloaders(config)
    print(
        f"Train size: {len(train_loader.dataset)}, "
        f"Val size: {len(val_loader.dataset)}, "
        f"pos_weight: {pos_weight:.2f}"
    )

    first_batch = next(iter(train_loader))
    input_shape = tuple(first_batch[0].shape[1:])
    print(f"Input shape: {input_shape}")

    model = build_model(config, input_shape).to(device)
    optimizer = Adam(model.parameters(), lr=config.lr)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))

    best_auc = 0.0

    for epoch in range(1, config.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_auc, _ = evaluate(model, val_loader, device)

        print(
            f"Epoch {epoch:3d} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val AUC: {val_auc:.4f}"
        )

        if wandb_run is not None:
            wandb_run.log(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_auc": val_auc,
                }
            )

        if val_auc > best_auc:
            best_auc = val_auc
            save_checkpoint(model, optimizer, epoch, val_auc, config, config.checkpoint_dir)

    if wandb_run is not None:
        wandb_run.summary["best_val_auc"] = best_auc
        wandb_run.finish()


def parse_args() -> TrainConfig:
    """Parse CLI arguments and config file.

    Returns:
        TrainConfig instance
    """
    parser = argparse.ArgumentParser(
        description="Train whale call detection model"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="cnn",
        choices=list(MODEL_REGISTRY.keys()),
        help="Model architecture to train",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for training",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Root data directory containing train2/, val2/, test2/",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="cache/spectrograms",
        help="Directory to cache spectrograms",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Directory to save checkpoints",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of DataLoader workers",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable wandb experiment tracking",
    )

    args = parser.parse_args()

    if args.config:
        config = TrainConfig.from_yaml(args.config)
    else:
        config = TrainConfig()

    if args.model != "cnn":
        config.model = args.model
    if args.epochs != 10:
        config.epochs = args.epochs
    if args.batch_size != 32:
        config.batch_size = args.batch_size
    if args.lr != 1e-3:
        config.lr = args.lr
    if args.data_dir != "data":
        config.data_dir = args.data_dir
    if args.cache_dir != "cache/spectrograms":
        config.cache_dir = args.cache_dir
    if args.checkpoint_dir != "checkpoints":
        config.checkpoint_dir = args.checkpoint_dir
    if args.workers != 4:
        config.workers = args.workers
    if args.no_wandb:
        config.no_wandb = True

    return config


if __name__ == "__main__":
    config = parse_args()
    main(config)
