"""Tests for WhaleDataset."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from src.whale_id.dataset import WhaleDataset
from src.whale_id.preprocess import SpectrogramConfig


class TestWhaleDatasetInit:
    def test_dataset_creation(self, synthetic_aif, default_config):
        """Verify dataset initializes correctly."""
        train_dir = synthetic_aif
        train_dir_parent = train_dir.parent
        train_subdir = train_dir_parent / "train2"
        train_subdir.mkdir(exist_ok=True)

        for f in synthetic_aif.glob("*_1.aif"):
            f.rename(train_subdir / f.name)
        for f in synthetic_aif.glob("*_0.aif"):
            f.rename(train_subdir / f.name)

        ds = WhaleDataset(train_dir_parent, "train", default_config)
        assert len(ds) == 2

    def test_dataset_invalid_split(self, synthetic_aif, default_config):
        """Verify invalid split raises error."""
        with pytest.raises(ValueError):
            WhaleDataset(synthetic_aif, "invalid", default_config)

    def test_dataset_missing_directory(self, tmp_path, default_config):
        """Verify missing data directory raises error."""
        with pytest.raises(ValueError):
            WhaleDataset(tmp_path, "train", default_config)


class TestWhaleDatasetGetitem:
    def test_dataset_getitem_shape(self, synthetic_aif, default_config):
        """Verify __getitem__ returns correct tensor shape."""
        train_dir = synthetic_aif.parent
        train_subdir = train_dir / "train2"
        train_subdir.mkdir(exist_ok=True)

        for f in synthetic_aif.glob("*_1.aif"):
            f.rename(train_subdir / f.name)
        for f in synthetic_aif.glob("*_0.aif"):
            f.rename(train_subdir / f.name)

        ds = WhaleDataset(train_dir, "train", default_config)
        spec, label = ds[0]

        assert spec.ndim == 3, f"Expected 3D tensor, got {spec.ndim}D"
        assert spec.shape[0] == 1, f"Expected channel dim 1, got {spec.shape[0]}"
        assert spec.dtype == torch.float32

    def test_dataset_label_whale(self, synthetic_aif, default_config):
        """Verify whale call files return label 1.0."""
        train_dir = synthetic_aif.parent
        train_subdir = train_dir / "train2"
        train_subdir.mkdir(exist_ok=True)

        for f in synthetic_aif.glob("*_1.aif"):
            f.rename(train_subdir / f.name)
        for f in synthetic_aif.glob("*_0.aif"):
            f.rename(train_subdir / f.name)

        ds = WhaleDataset(train_dir, "train", default_config)
        spec, label = ds[0]

        assert label == 1.0

    def test_dataset_label_noise(self, synthetic_aif, default_config):
        """Verify noise files return label 0.0."""
        train_dir = synthetic_aif.parent
        train_subdir = train_dir / "train2"
        train_subdir.mkdir(exist_ok=True)

        for f in synthetic_aif.glob("*_1.aif"):
            f.rename(train_subdir / f.name)
        for f in synthetic_aif.glob("*_0.aif"):
            f.rename(train_subdir / f.name)

        ds = WhaleDataset(train_dir, "train", default_config)
        spec, label = ds[1]

        assert label == 0.0

    def test_dataset_label_test(self, synthetic_aif, default_config):
        """Verify test files return label -1.0."""
        test_dir = synthetic_aif.parent
        test_subdir = test_dir / "test2"
        test_subdir.mkdir(exist_ok=True)

        for f in synthetic_aif.glob("*Test*.aif"):
            f.rename(test_subdir / f.name)

        ds = WhaleDataset(test_dir, "test", default_config)
        spec, label = ds[0]

        assert label == -1.0


class TestWhaleDatasetCache:
    def test_dataset_cache_creates_file(self, synthetic_aif, default_config, tmp_path):
        """Verify cache files are created when cache_dir is set."""
        train_dir = synthetic_aif.parent
        train_subdir = train_dir / "train2"
        train_subdir.mkdir(exist_ok=True)

        for f in synthetic_aif.glob("*_1.aif"):
            f.rename(train_subdir / f.name)
        for f in synthetic_aif.glob("*_0.aif"):
            f.rename(train_subdir / f.name)

        cache_dir = tmp_path / "cache"
        ds = WhaleDataset(train_dir, "train", default_config, cache_dir=cache_dir)

        spec, label = ds[0]

        cache_files = list(cache_dir.glob("*.npy"))
        assert len(cache_files) == 1, f"Expected 1 cache file, found {len(cache_files)}"

    def test_dataset_cache_hit(self, synthetic_aif, default_config, tmp_path):
        """Verify second load reads from cache."""
        train_dir = synthetic_aif.parent
        train_subdir = train_dir / "train2"
        train_subdir.mkdir(exist_ok=True)

        for f in synthetic_aif.glob("*_1.aif"):
            f.rename(train_subdir / f.name)
        for f in synthetic_aif.glob("*_0.aif"):
            f.rename(train_subdir / f.name)

        cache_dir = tmp_path / "cache"
        ds = WhaleDataset(train_dir, "train", default_config, cache_dir=cache_dir)

        # First load - should compute and cache
        spec1, label1 = ds[0]
        cache_file = list(cache_dir.glob("*.npy"))[0]

        # Verify cache file was created
        assert cache_file.exists()

        # Second load - should read from cache
        spec2, label2 = ds[0]

        # Spectrograms should be identical
        assert torch.allclose(spec1, spec2)


class TestWhaleDatasetPosWeight:
    def test_pos_weight_balanced(self, synthetic_aif, default_config):
        """Verify pos_weight calculation for balanced data."""
        train_dir = synthetic_aif.parent
        train_subdir = train_dir / "train2"
        train_subdir.mkdir(exist_ok=True)

        for f in synthetic_aif.glob("*_1.aif"):
            f.rename(train_subdir / f.name)
        for f in synthetic_aif.glob("*_0.aif"):
            f.rename(train_subdir / f.name)

        ds = WhaleDataset(train_dir, "train", default_config)

        assert ds.pos_weight == 1.0

    def test_pos_weight_imbalanced(self, synthetic_aif, default_config, tmp_path):
        """Verify pos_weight for imbalanced data."""
        import shutil

        train_dir = tmp_path
        train_subdir = train_dir / "train2"
        train_subdir.mkdir(exist_ok=True)

        for f in synthetic_aif.glob("*_1.aif"):
            shutil.copy(f, train_subdir / f.name)
        for f in synthetic_aif.glob("*_0.aif"):
            shutil.copy(f, train_subdir / f.name)

        whale_file = list(train_subdir.glob("*_1.aif"))[0]
        for i in range(9):
            shutil.copy(whale_file, train_subdir / f"noise_{i}_0.aif")

        ds = WhaleDataset(train_dir, "train", default_config)

        assert ds.pos_weight == 10.0

    def test_pos_weight_test_set(self, synthetic_aif, default_config):
        """Verify pos_weight is 1.0 for test set (no labels)."""
        test_dir = synthetic_aif.parent
        test_subdir = test_dir / "test2"
        test_subdir.mkdir(exist_ok=True)

        for f in synthetic_aif.glob("*Test*.aif"):
            f.rename(test_subdir / f.name)

        ds = WhaleDataset(test_dir, "test", default_config)

        assert ds.pos_weight == 1.0
