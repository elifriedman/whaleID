"""PyTorch dataset for BEATs-based whale call classification."""

from pathlib import Path
from typing import Optional, Sequence

import librosa
import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocess import parse_label


TARGET_SR = 16000
TARGET_SAMPLES = 32000  # 2 seconds at 16kHz


class BEATsWhaleDataset(Dataset):
    """Dataset returning fixed-length 16kHz waveforms for BEATs.

    Each item is a (waveform[32000], label) pair. Audio is resampled
    from native 2kHz to 16kHz. Clips shorter than 2s are zero-padded
    on the right; clips longer are truncated from the right.

    Args:
        data_dir: Root data directory with {split}2/ subdirectories.
        split: One of "train", "val", "test".
        files: Optional explicit list of Path objects. When provided,
               data_dir and split are ignored (used for overfit tests).
    """

    def __init__(
        self,
        data_dir: Optional[Path | str] = None,
        split: Optional[str] = None,
        files: Optional[Sequence[Path]] = None,
        sr: int = 16000
    ):
        if files is not None:
            self.audio_files = [Path(f) for f in files]
        else:
            if data_dir is None or split is None:
                raise ValueError("Either files or (data_dir, split) must be provided")
            audio_dir = Path(data_dir) / f"{split}2"
            if not audio_dir.exists():
                raise ValueError(f"Audio directory not found: {audio_dir}")
            self.audio_files = sorted(audio_dir.glob("*.aif"))
            if not self.audio_files:
                raise ValueError(f"No .aif files found in {audio_dir}")

        self.labels = [parse_label(f) for f in self.audio_files]

        labeled = [l for l in self.labels if l is not None]
        self.n_positive = sum(1 for l in labeled if l == 1)
        self.n_negative = sum(1 for l in labeled if l == 0)
        self.sample_rate = sr

    def __len__(self) -> int:
        return len(self.audio_files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Load and return (waveform[32000], label) pair."""
        audio_path = self.audio_files[idx]
        label = self.labels[idx]

        audio, sr = librosa.load(audio_path, sr=None, dtype="float32")
        if audio.ndim > 1:
            audio = audio[:, 0]

        # Resample to target sample rate
        if sr != self.sample_rate:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)

        # Pad or truncate to exactly 2 seconds at target sample rate
        target_samples = int(2.0 * self.sample_rate)
        if len(audio) < target_samples:
            audio = np.pad(audio, (0, target_samples - len(audio)))
        else:
            audio = audio[:target_samples]

        waveform = torch.from_numpy(audio)  # [32000], float32

        if label is None:
            label_tensor = torch.tensor(-1.0, dtype=torch.float32)
        else:
            label_tensor = torch.tensor(float(label), dtype=torch.float32)

        return waveform, label_tensor

    @property
    def pos_weight(self) -> float:
        """n_negative / n_positive for BCEWithLogitsLoss pos_weight."""
        if self.n_positive == 0:
            return 1.0
        return float(self.n_negative) / float(self.n_positive)


class BalancedBEATsWhaleDataset(BEATsWhaleDataset):
    """Balanced dataset with equal positive and negative samples per epoch.

    Includes all positive samples and randomly samples an equal number of
    negative samples each epoch. Call resample_negatives(epoch) at the start
    of each training epoch to get fresh negative samples.

    Args:
        data_dir: Root data directory with {split}2/ subdirectories.
        split: One of "train", "val", "test".
        files: Optional explicit list of Path objects.
        seed: Random seed for negative sampling (default 42).
    """

    def __init__(
        self,
        data_dir: Optional[Path | str] = None,
        split: Optional[str] = None,
        files: Optional[Sequence[Path]] = None,
        sr: int = 16000,
        seed: int = 42,
    ):
        super().__init__(data_dir=data_dir, split=split, files=files, sr=sr)
        self.seed = seed
        self.positive_idx = [i for i, label in enumerate(self.labels) if label == 1]
        self.negative_idx = [i for i, label in enumerate(self.labels) if label == 0]
        self.resample_negatives(0)

    def resample_negatives(self, epoch: int) -> None:
        """Resample negatives for the given epoch. Call at start of each epoch."""
        if not self.positive_idx or not self.negative_idx:
            self.balanced_idx = list(self.positive_idx or self.negative_idx)
        else:
            rng = np.random.RandomState(self.seed + epoch)
            sampled_neg = rng.choice(self.negative_idx, size=len(self.positive_idx), replace=False)
            self.balanced_idx = self.positive_idx + list(sampled_neg)
            rng.shuffle(self.balanced_idx)

    def __len__(self) -> int:
        return len(self.balanced_idx)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        actual_idx = self.balanced_idx[idx]
        return super().__getitem__(actual_idx)
