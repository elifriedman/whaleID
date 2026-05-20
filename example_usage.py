"""Example usage of the preprocessing pipeline."""
from src.whale_id.dataset import WhaleDataset
from src.whale_id.preprocess import SpectrogramConfig


def main():
    # Create a mel spectrogram config
    config = SpectrogramConfig(
        type="mel",
        sample_rate=2000,
        n_fft=256,
        hop_length=32,
        n_mels=64,
        top_db=80.0,
    )

    # Load training dataset
    train_ds = WhaleDataset("data", "train", config)
    print(f"Training set size: {len(train_ds)}")
    print(f"Positive class weight: {train_ds.pos_weight:.2f}")

    # Load a sample
    spec, label = train_ds[0]
    print(f"\nSample spectrogram shape: {spec.shape}")
    print(f"Sample label: {label} (1 = whale call, 0 = noise)")
    print(f"Spectrogram value range: [{spec.min():.2f}, {spec.max():.2f}] dB")

    # Load validation set
    val_ds = WhaleDataset("data", "val", config)
    print(f"\nValidation set size: {len(val_ds)}")
    print(f"Validation positive weight: {val_ds.pos_weight:.2f}")

    # Load test set (no labels)
    test_ds = WhaleDataset("data", "test", config)
    print(f"\nTest set size: {len(test_ds)}")
    test_spec, test_label = test_ds[0]
    print(f"Test label (should be -1.0): {test_label}")

    # Example: Using different spectrogram types
    print("\n--- Different Spectrogram Types ---")

    # STFT
    stft_config = SpectrogramConfig(type="stft")
    stft_ds = WhaleDataset("data", "train", stft_config)
    stft_spec, _ = stft_ds[0]
    print(f"STFT spectrogram shape: {stft_spec.shape}")

    # CQT
    cqt_config = SpectrogramConfig(type="cqt", fmin=50.0)
    cqt_ds = WhaleDataset("data", "train", cqt_config)
    cqt_spec, _ = cqt_ds[0]
    print(f"CQT spectrogram shape: {cqt_spec.shape}")

    # Example: Using caching for faster iteration
    print("\n--- Using Cache ---")
    cache_config = SpectrogramConfig(type="mel", n_mels=64)
    cached_ds = WhaleDataset(
        "data", "train", cache_config, cache_dir="cache/spectrograms"
    )
    print(f"First load (computes and caches)...")
    spec1, _ = cached_ds[0]

    print(f"Second load (reads from cache)...")
    spec2, _ = cached_ds[0]

    print(f"Specs are identical: {spec1.allclose(spec2)}")


if __name__ == "__main__":
    main()
