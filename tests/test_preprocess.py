"""Tests for preprocessing functions."""
import numpy as np
import pytest

from src.whale_id.preprocess import (
    SpectrogramConfig,
    SpectrogramType,
    compute_spectrogram,
    load_audio,
    parse_label,
)


class TestLoadAudio:
    def test_load_audio_shape(self, synthetic_aif):
        """Verify loaded audio has correct length."""
        whale_path = synthetic_aif / "20090101_000000_001s0ms_TRAIN0001_1.aif"
        audio = load_audio(whale_path)

        assert audio.shape == (4000,), f"Expected shape (4000,), got {audio.shape}"

    def test_load_audio_dtype(self, synthetic_aif):
        """Verify loaded audio is float32."""
        whale_path = synthetic_aif / "20090101_000000_001s0ms_TRAIN0001_1.aif"
        audio = load_audio(whale_path)

        assert audio.dtype == np.float32, f"Expected float32, got {audio.dtype}"

    def test_load_audio_bounds(self, synthetic_aif):
        """Verify audio values are in reasonable range."""
        whale_path = synthetic_aif / "20090101_000000_001s0ms_TRAIN0001_1.aif"
        audio = load_audio(whale_path)

        assert np.all(np.isfinite(audio)), "Audio contains NaN or inf"
        assert np.max(np.abs(audio)) <= 1.0, "Audio values exceed ±1.0"


class TestParseLabel:
    def test_parse_label_whale(self):
        """Verify _1 suffix returns 1."""
        label = parse_label("20090101_000000_001s0ms_TRAIN0001_1.aif")
        assert label == 1

    def test_parse_label_noise(self):
        """Verify _0 suffix returns 0."""
        label = parse_label("20090101_000000_002s0ms_TRAIN0002_0.aif")
        assert label == 0

    def test_parse_label_test(self):
        """Verify no suffix returns None."""
        label = parse_label("20090101_000000_003s0ms_Test0001.aif")
        assert label is None

    def test_parse_label_with_path(self, synthetic_aif):
        """Verify label parsing works with Path objects."""
        whale_path = synthetic_aif / "20090101_000000_001s0ms_TRAIN0001_1.aif"
        label = parse_label(whale_path)
        assert label == 1


class TestComputeSpectrogramMel:
    def test_mel_spectrogram_shape(self, synthetic_aif, default_config):
        """Verify mel spectrogram has correct shape."""
        whale_path = synthetic_aif / "20090101_000000_001s0ms_TRAIN0001_1.aif"
        audio = load_audio(whale_path)
        spec = compute_spectrogram(audio, default_config)

        assert spec.shape[0] == default_config.n_mels
        assert spec.shape[1] > 0

    def test_mel_spectrogram_dtype(self, synthetic_aif, default_config):
        """Verify mel spectrogram is float32."""
        whale_path = synthetic_aif / "20090101_000000_001s0ms_TRAIN0001_1.aif"
        audio = load_audio(whale_path)
        spec = compute_spectrogram(audio, default_config)

        assert spec.dtype == np.float32

    def test_mel_spectrogram_finite(self, synthetic_aif, default_config):
        """Verify mel spectrogram contains no NaN or inf."""
        whale_path = synthetic_aif / "20090101_000000_001s0ms_TRAIN0001_1.aif"
        audio = load_audio(whale_path)
        spec = compute_spectrogram(audio, default_config)

        assert np.all(np.isfinite(spec)), "Spectrogram contains NaN or inf"

    def test_mel_spectrogram_log_amplitude(self, synthetic_aif, default_config):
        """Verify mel spectrogram values are in log scale (≤ 0)."""
        whale_path = synthetic_aif / "20090101_000000_001s0ms_TRAIN0001_1.aif"
        audio = load_audio(whale_path)
        spec = compute_spectrogram(audio, default_config)

        assert np.all(spec <= 0), "Log spectrogram should have values ≤ 0"


class TestComputeSpectrogramSTFT:
    def test_stft_spectrogram_shape(self, synthetic_aif):
        """Verify STFT spectrogram has correct shape."""
        config = SpectrogramConfig(
            type="stft",
            sample_rate=2000,
            n_fft=256,
            hop_length=32,
        )
        whale_path = synthetic_aif / "20090101_000000_001s0ms_TRAIN0001_1.aif"
        audio = load_audio(whale_path)
        spec = compute_spectrogram(audio, config)

        assert spec.shape[0] == config.n_fft // 2 + 1
        assert spec.shape[1] > 0

    def test_stft_spectrogram_finite(self, synthetic_aif):
        """Verify STFT spectrogram contains no NaN or inf."""
        config = SpectrogramConfig(
            type="stft",
            sample_rate=2000,
            n_fft=256,
            hop_length=32,
        )
        whale_path = synthetic_aif / "20090101_000000_001s0ms_TRAIN0001_1.aif"
        audio = load_audio(whale_path)
        spec = compute_spectrogram(audio, config)

        assert np.all(np.isfinite(spec)), "Spectrogram contains NaN or inf"


class TestComputeSpectrogramCQT:
    def test_cqt_spectrogram_shape(self, synthetic_aif):
        """Verify CQT spectrogram has correct shape."""
        config = SpectrogramConfig(
            type="cqt",
            sample_rate=2000,
            hop_length=32,
            n_bins=84,
            bins_per_octave=36,
            fmin=50.0,
        )
        whale_path = synthetic_aif / "20090101_000000_001s0ms_TRAIN0001_1.aif"
        audio = load_audio(whale_path)
        spec = compute_spectrogram(audio, config)

        assert spec.shape[0] == config.n_bins
        assert spec.shape[1] > 0

    def test_cqt_spectrogram_finite(self, synthetic_aif):
        """Verify CQT spectrogram contains no NaN or inf."""
        config = SpectrogramConfig(
            type="cqt",
            sample_rate=2000,
            hop_length=32,
            n_bins=84,
            bins_per_octave=36,
            fmin=50.0,
        )
        whale_path = synthetic_aif / "20090101_000000_001s0ms_TRAIN0001_1.aif"
        audio = load_audio(whale_path)
        spec = compute_spectrogram(audio, config)

        assert np.all(np.isfinite(spec)), "Spectrogram contains NaN or inf"


class TestSpectrogramConfig:
    def test_config_hash_consistent(self):
        """Verify config hash is deterministic."""
        config1 = SpectrogramConfig(type="mel", n_mels=64)
        config2 = SpectrogramConfig(type="mel", n_mels=64)

        assert config1.config_hash() == config2.config_hash()

    def test_config_hash_different(self):
        """Verify different configs produce different hashes."""
        config1 = SpectrogramConfig(type="mel", n_mels=64)
        config2 = SpectrogramConfig(type="mel", n_mels=32)

        assert config1.config_hash() != config2.config_hash()

    def test_config_invalid_type(self):
        """Verify invalid spectrogram type raises error."""
        with pytest.raises(ValueError):
            SpectrogramConfig(type="invalid")
