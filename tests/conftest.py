"""Shared test fixtures."""
import numpy as np
import pytest
import soundfile

from src.whale_id.preprocess import SpectrogramConfig


@pytest.fixture
def synthetic_aif(tmp_path):
    """Create a temporary directory with synthetic .aif files.

    Creates:
    - 20090101_000000_001s0ms_TRAIN0001_1.aif (whale call, 200 Hz sine wave)
    - 20090101_000000_002s0ms_TRAIN0002_0.aif (noise, silence)
    - 20090101_000000_003s0ms_Test0001.aif (unlabeled test file)
    """
    sample_rate = 2000
    duration = 2.0
    n_samples = int(sample_rate * duration)

    whale_freq = 200
    t = np.arange(n_samples, dtype=np.float32) / sample_rate
    whale_audio = 0.1 * np.sin(2 * np.pi * whale_freq * t).astype(np.float32)

    noise_audio = np.zeros(n_samples, dtype=np.float32)

    whale_path = tmp_path / "20090101_000000_001s0ms_TRAIN0001_1.aif"
    soundfile.write(whale_path, whale_audio, sample_rate, format="AIFF")

    noise_path = tmp_path / "20090101_000000_002s0ms_TRAIN0002_0.aif"
    soundfile.write(noise_path, noise_audio, sample_rate, format="AIFF")

    test_path = tmp_path / "20090101_000000_003s0ms_Test0001.aif"
    soundfile.write(test_path, noise_audio, sample_rate, format="AIFF")

    return tmp_path


@pytest.fixture
def default_config():
    """Create a SpectrogramConfig with small sizes for fast tests."""
    return SpectrogramConfig(
        type="mel",
        sample_rate=2000,
        n_fft=256,
        hop_length=32,
        n_mels=32,
        top_db=80.0,
    )
