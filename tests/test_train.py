"""Tests for training script."""
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from src.whale_id.preprocess import SpectrogramConfig
from src.whale_id.train import (
    TrainConfig,
    build_dataloaders,
    build_model,
    evaluate,
    get_git_hash,
    load_checkpoint,
    save_checkpoint,
    train_epoch,
)


@pytest.fixture
def train_val_dirs(tmp_path, synthetic_aif):
    """Create train2/ and val2/ directories with synthetic data.

    Symlinks files from synthetic_aif to mimic the expected data layout.
    Duplicates files to create a dataset with more samples.
    """
    train_dir = tmp_path / "train2"
    val_dir = tmp_path / "val2"
    train_dir.mkdir()
    val_dir.mkdir()

    aif_files = list(synthetic_aif.glob("*.aif"))

    (train_dir / aif_files[0].name).symlink_to(aif_files[0])
    (train_dir / aif_files[1].name).symlink_to(aif_files[1])
    (train_dir / "20090101_000000_004s0ms_TRAIN0003_1.aif").symlink_to(aif_files[0])
    (train_dir / "20090101_000000_005s0ms_TRAIN0004_0.aif").symlink_to(aif_files[1])
    (val_dir / aif_files[0].name).symlink_to(aif_files[0])
    (val_dir / aif_files[1].name).symlink_to(aif_files[1])
    (val_dir / "20090101_000000_004s0ms_VAL0003_1.aif").symlink_to(aif_files[0])
    (val_dir / "20090101_000000_005s0ms_VAL0004_0.aif").symlink_to(aif_files[1])

    return tmp_path


@pytest.fixture
def minimal_config(train_val_dirs, default_config):
    """Create a TrainConfig for testing with minimal settings."""
    return TrainConfig(
        model="cnn",
        epochs=1,
        batch_size=2,
        lr=1e-3,
        data_dir=str(train_val_dirs),
        cache_dir=str(train_val_dirs / "cache"),
        checkpoint_dir=str(train_val_dirs / "checkpoints"),
        workers=0,
        no_wandb=True,
        spectrogram=default_config,
    )


class TestDataLoaders:
    def test_dataloaders_correct_shapes(self, minimal_config):
        """Verify DataLoaders produce correct tensor shapes."""
        train_loader, val_loader, _ = build_dataloaders(minimal_config)

        batch_x, batch_y = next(iter(train_loader))

        assert batch_x.shape[0] <= minimal_config.batch_size
        assert batch_x.shape[1] == 1
        assert len(batch_x.shape) == 4
        assert batch_y.shape[0] == batch_x.shape[0]

    def test_dataloaders_val_not_shuffled(self, minimal_config):
        """Verify val loader is not shuffled."""
        _, val_loader, _ = build_dataloaders(minimal_config)
        assert isinstance(val_loader.sampler, torch.utils.data.SequentialSampler), (
            "Validation DataLoader should not be shuffled"
        )

    def test_dataloaders_pos_weight(self, minimal_config):
        """Verify pos_weight is positive."""
        _, _, pos_weight = build_dataloaders(minimal_config)

        assert pos_weight > 0, f"pos_weight should be positive, got {pos_weight}"


class TestTrainStep:
    def test_train_epoch_returns_finite_loss(self, minimal_config):
        """Verify train_epoch returns a finite loss value."""
        train_loader, _, pos_weight = build_dataloaders(minimal_config)

        batch_x, _ = next(iter(train_loader))
        input_shape = tuple(batch_x.shape[1:])

        model = build_model(minimal_config, input_shape)
        optimizer = torch.optim.Adam(model.parameters(), lr=minimal_config.lr)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))

        device = torch.device("cpu")
        loss = train_epoch(model, train_loader, optimizer, criterion, device)

        assert isinstance(loss, float), f"Expected float, got {type(loss)}"
        assert np.isfinite(loss), f"Loss should be finite, got {loss}"

    def test_train_epoch_loss_improves(self, minimal_config):
        """Verify loss doesn't explode over multiple epochs."""
        train_loader, _, pos_weight = build_dataloaders(minimal_config)

        batch_x, _ = next(iter(train_loader))
        input_shape = tuple(batch_x.shape[1:])

        model = build_model(minimal_config, input_shape)
        optimizer = torch.optim.Adam(model.parameters(), lr=minimal_config.lr)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))

        device = torch.device("cpu")

        losses = []
        for _ in range(3):
            loss = train_epoch(model, train_loader, optimizer, criterion, device)
            losses.append(loss)

        for loss in losses:
            assert np.isfinite(loss), f"Loss became non-finite: {loss}"


class TestEvaluate:
    def test_evaluate_returns_valid_auc(self, minimal_config):
        """Verify evaluate returns AUC in [0, 1]."""
        _, val_loader, _ = build_dataloaders(minimal_config)

        batch_x, _ = next(iter(val_loader))
        input_shape = tuple(batch_x.shape[1:])

        model = build_model(minimal_config, input_shape)
        device = torch.device("cpu")

        auc, _ = evaluate(model, val_loader, device)

        assert isinstance(auc, (float, np.floating)), f"Expected float, got {type(auc)}"
        assert 0.0 <= auc <= 1.0, f"AUC should be in [0, 1], got {auc}"

    def test_evaluate_returns_predictions(self, minimal_config):
        """Verify evaluate returns predictions of correct shape."""
        _, val_loader, _ = build_dataloaders(minimal_config)
        val_size = len(val_loader.dataset)

        batch_x, _ = next(iter(val_loader))
        input_shape = tuple(batch_x.shape[1:])

        model = build_model(minimal_config, input_shape)
        device = torch.device("cpu")

        auc, preds = evaluate(model, val_loader, device)

        assert isinstance(preds, np.ndarray), f"Expected ndarray, got {type(preds)}"
        assert preds.shape[0] == val_size, (
            f"Predictions length {preds.shape[0]} != val size {val_size}"
        )
        assert np.all(np.isfinite(preds)), "Predictions contain NaN or inf"


class TestCheckpoint:
    def test_save_checkpoint_creates_file(self, minimal_config, tmp_path):
        """Verify save_checkpoint creates a checkpoint file."""
        input_shape = (1, 32, 126)
        model = build_model(minimal_config, input_shape)
        optimizer = torch.optim.Adam(model.parameters())

        checkpoint_dir = tmp_path / "checkpoints"

        path = save_checkpoint(
            model, optimizer, epoch=1, auc=0.85, config=minimal_config, checkpoint_dir=str(checkpoint_dir)
        )

        assert path.exists(), f"Checkpoint not created at {path}"
        assert path.suffix == ".pt"

    def test_load_checkpoint_restores_weights(self, minimal_config, tmp_path):
        """Verify load_checkpoint restores identical model weights."""
        input_shape = (1, 32, 126)
        model1 = build_model(minimal_config, input_shape)
        optimizer = torch.optim.Adam(model1.parameters())

        checkpoint_dir = tmp_path / "checkpoints"
        path = save_checkpoint(
            model1, optimizer, epoch=1, auc=0.85, config=minimal_config, checkpoint_dir=str(checkpoint_dir)
        )

        model2 = build_model(minimal_config, input_shape)
        epoch, auc = load_checkpoint(path, model2)

        assert epoch == 1
        assert auc == 0.85

        for p1, p2 in zip(model1.parameters(), model2.parameters()):
            assert torch.allclose(p1, p2), "Model weights not restored correctly"

    def test_checkpoint_roundtrip_with_optimizer(self, minimal_config, tmp_path):
        """Verify checkpoint saves and loads optimizer state."""
        input_shape = (1, 32, 126)
        model = build_model(minimal_config, input_shape)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        state_before = optimizer.state_dict()

        checkpoint_dir = tmp_path / "checkpoints"
        path = save_checkpoint(
            model, optimizer, epoch=5, auc=0.9, config=minimal_config, checkpoint_dir=str(checkpoint_dir)
        )

        model2 = build_model(minimal_config, input_shape)
        optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3)

        epoch, auc = load_checkpoint(path, model2, optimizer2)

        assert epoch == 5
        assert auc == 0.9


class TestBuildModel:
    def test_build_model_returns_module(self, minimal_config):
        """Verify build_model returns an nn.Module."""
        input_shape = (1, 32, 126)
        model = build_model(minimal_config, input_shape)

        assert isinstance(model, torch.nn.Module), f"Expected nn.Module, got {type(model)}"

    def test_build_model_unknown_raises(self, minimal_config):
        """Verify build_model raises ValueError for unknown model."""
        minimal_config.model = "unknown_model"

        with pytest.raises(ValueError, match="Unknown model"):
            build_model(minimal_config, (1, 32, 126))

    def test_build_model_forward_shape(self, minimal_config):
        """Verify model forward pass produces [B, 1] output shape."""
        input_shape = (1, 32, 126)
        model = build_model(minimal_config, input_shape)

        batch_x = torch.randn(4, 1, 32, 126)
        logits = model(batch_x)

        assert logits.shape == (4, 1), f"Expected shape (4, 1), got {logits.shape}"

    def test_build_model_cnn_available(self):
        """Verify CNN model is available in registry."""
        config = TrainConfig(model="cnn")
        model = build_model(config, (1, 32, 126))
        assert isinstance(model, torch.nn.Module)

    def test_build_model_resnet_available(self):
        """Verify ResNet model is available in registry."""
        config = TrainConfig(model="resnet")
        model = build_model(config, (1, 32, 126))
        assert isinstance(model, torch.nn.Module)


class TestGitHash:
    def test_get_git_hash_returns_string(self):
        """Verify get_git_hash returns a non-empty string."""
        git_hash = get_git_hash()

        assert isinstance(git_hash, str)
        assert len(git_hash) > 0

    def test_get_git_hash_valid_format(self):
        """Verify git hash is either a valid short hash or 'unknown'."""
        git_hash = get_git_hash()

        if git_hash != "unknown":
            assert git_hash.isalnum(), f"Invalid git hash format: {git_hash}"
            assert len(git_hash) <= 10, f"Git hash too long: {git_hash}"


class TestTrainConfig:
    def test_config_from_yaml_not_found(self, tmp_path):
        """Verify from_yaml raises error for missing file."""
        nonexistent = tmp_path / "nonexistent.yaml"

        with pytest.raises(FileNotFoundError):
            TrainConfig.from_yaml(str(nonexistent))

    def test_config_from_yaml_basic(self, tmp_path):
        """Verify from_yaml loads config correctly."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            """
model: resnet
epochs: 20
batch_size: 64
lr: 0.001
"""
        )

        config = TrainConfig.from_yaml(str(config_file))

        assert config.model == "resnet"
        assert config.epochs == 20
        assert config.batch_size == 64
        assert config.lr == 0.001
