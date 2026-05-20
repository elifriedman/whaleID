"""Audio preprocessing and spectrogram generation."""
import hashlib
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

import librosa
import numpy as np


class SpectrogramType(str, Enum):
    MEL = "mel"
    STFT = "stft"
    CQT = "cqt"


@dataclass
class SpectrogramConfig:
    """Configuration for spectrogram generation."""

    type: str = SpectrogramType.MEL
    sample_rate: int = 2000
    n_fft: int = 256
    hop_length: int = 32
    n_mels: int = 64
    fmin: float = 0.0
    fmax: Optional[float] = None
    bins_per_octave: int = 36
    n_bins: int = 84
    top_db: Optional[float] = 80.0
    power: float = 2.0

    def __post_init__(self):
        if self.type not in ["mel", "stft", "cqt"]:
            raise ValueError(f"Invalid spectrogram type: {self.type}")

    def config_hash(self) -> str:
        """Generate hash of config for caching."""
        config_str = (
            f"{self.type}_{self.sample_rate}_{self.n_fft}_{self.hop_length}_"
            f"{self.n_mels}_{self.fmin}_{self.fmax}_{self.bins_per_octave}_"
            f"{self.n_bins}_{self.top_db}_{self.power}"
        )
        return hashlib.md5(config_str.encode()).hexdigest()[:8]


def load_audio(path: Path | str) -> np.ndarray:
    """Load audio file and return as 1D float32 array.

    Args:
        path: Path to .aif file

    Returns:
        Float32 numpy array of audio samples
    """
    audio, sr = librosa.load(path, sr=None, dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]
    return audio


def compute_spectrogram(
    audio: np.ndarray, config: SpectrogramConfig
) -> np.ndarray:
    """Compute spectrogram from audio.

    Args:
        audio: Float32 audio array
        config: SpectrogramConfig instance

    Returns:
        Float32 spectrogram array of shape (freq_bins, time_frames)
    """
    fmax = config.fmax if config.fmax is not None else config.sample_rate / 2

    if config.type == SpectrogramType.MEL:
        spec = librosa.feature.melspectrogram(
            y=audio,
            sr=config.sample_rate,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            n_mels=config.n_mels,
            fmin=config.fmin,
            fmax=fmax,
            power=config.power,
        )
    elif config.type == SpectrogramType.STFT:
        spec = np.abs(
            librosa.stft(
                audio,
                n_fft=config.n_fft,
                hop_length=config.hop_length,
            )
        )
        spec = spec ** (config.power / 2)
    elif config.type == SpectrogramType.CQT:
        spec = np.abs(
            librosa.cqt(
                audio,
                sr=config.sample_rate,
                hop_length=config.hop_length,
                n_bins=config.n_bins,
                bins_per_octave=config.bins_per_octave,
                fmin=config.fmin,
            )
        )
        spec = spec ** (config.power / 2)
    else:
        raise ValueError(f"Unknown spectrogram type: {config.type}")

    spec_db = librosa.power_to_db(
        spec, ref=np.max, top_db=config.top_db
    )

    return spec_db.astype(np.float32)


def parse_label(path: Path | str) -> Optional[int]:
    """Extract label from filename.

    Args:
        path: Path to audio file

    Returns:
        1 for whale call, 0 for noise, None if no label found (test set)
    """
    filename = Path(path).stem
    if filename.endswith("_1"):
        return 1
    elif filename.endswith("_0"):
        return 0
    else:
        return None


def cache_path(
    audio_path: Path | str, config: SpectrogramConfig, cache_dir: Path | str
) -> Path:
    """Generate cache file path for spectrogram.

    Args:
        audio_path: Path to audio file
        config: SpectrogramConfig instance
        cache_dir: Directory to store cache files

    Returns:
        Path to cache file
    """
    cache_dir = Path(cache_dir)
    audio_name = Path(audio_path).stem
    config_hash = config.config_hash()
    return cache_dir / f"{audio_name}_{config_hash}.npy"
