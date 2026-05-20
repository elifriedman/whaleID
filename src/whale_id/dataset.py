"""PyTorch dataset for whale call audio."""
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocess import SpectrogramConfig, cache_path, compute_spectrogram, load_audio, parse_label


class WhaleDataset(Dataset):
    """PyTorch dataset for whale call classification."""

    def __init__(
        self,
        data_dir: Path | str,
        split: str,
        config: SpectrogramConfig,
        cache_dir: Optional[Path | str] = None,
        transform=None,
    ):
        """Initialize dataset.

        Args:
            data_dir: Root data directory containing {train,val,test}2/ subdirs
            split: One of "train", "val", "test"
            config: SpectrogramConfig for preprocessing
            cache_dir: Optional directory to cache spectrograms as .npy files
            transform: Optional callable to apply to spectrograms
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.config = config
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.transform = transform

        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        audio_dir = self.data_dir / f"{split}2"
        if not audio_dir.exists():
            raise ValueError(f"Audio directory not found: {audio_dir}")

        self.audio_files = sorted(audio_dir.glob("*.aif"))
        if not self.audio_files:
            raise ValueError(f"No .aif files found in {audio_dir}")

        self.labels = [parse_label(f) for f in self.audio_files]

        train_labels = [l for l in self.labels if l is not None]
        if train_labels:
            self.n_positive = sum(1 for l in train_labels if l == 1)
            self.n_negative = sum(1 for l in train_labels if l == 0)
        else:
            self.n_positive = 0
            self.n_negative = 0

    def __len__(self) -> int:
        return len(self.audio_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Load spectrogram and label.

        Returns:
            Tuple of (spectrogram tensor [1, H, W], label tensor)
            Label is float tensor for train/val, -1.0 for test
        """
        audio_path = self.audio_files[idx]
        label = self.labels[idx]

        if self.cache_dir:
            cache_file = cache_path(audio_path, self.config, self.cache_dir)
            if cache_file.exists():
                spec = np.load(cache_file)
            else:
                audio = load_audio(audio_path)
                spec = compute_spectrogram(audio, self.config)
                np.save(cache_file, spec)
        else:
            audio = load_audio(audio_path)
            spec = compute_spectrogram(audio, self.config)

        if self.transform:
            spec = self.transform(spec)

        spec_tensor = torch.from_numpy(spec).unsqueeze(0).float()

        if label is None:
            label_tensor = torch.tensor(-1.0, dtype=torch.float32)
        else:
            label_tensor = torch.tensor(float(label), dtype=torch.float32)

        return spec_tensor, label_tensor

    @property
    def pos_weight(self) -> float:
        """Positive class weight for imbalanced datasets.

        Used with BCEWithLogitsLoss: pos_weight = n_negative / n_positive
        """
        if self.n_positive == 0:
            return 1.0
        return float(self.n_negative) / float(self.n_positive)
