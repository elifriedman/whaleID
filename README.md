# whaleID

A PyTorch-based pipeline for training and evaluating binary classification models on the Right Whale Call dataset. This repository implements two approaches:
- **BEATs**: Audio foundation model fine-tuning with configurable augmentations
- **CNN**: ResNet18-based spectrogram classification

## Setup

### Requirements
- Python >= 3.12
- CUDA-capable GPU (recommended for training)

### Installation

```bash
# Create and activate virtual environment
.venv/bin/python -m venv .venv
source .venv/bin/activate

# Install dependencies
.venv/bin/uv add -r requirements.txt
```

## Data

The dataset contains labeled audio files organized by split:

```
data/
├── train2/        # 4621 whale calls + 34822 noise files (heavily imbalanced)
├── val2/          # Validation set
└── test2/         # Test set (no labels)
```

Each file follows the naming convention: `*_0.aif` (noise) or `*_1.aif` (whale call).

## Quick Start

### BEATs Model (Recommended)

Fine-tune a pretrained BEATs audio foundation model:

```bash
./.venv/bin/python -m src.whale_id.finetune \
  --model beats \
  --checkpoint models/BEATs_iter3_plus_AS2M.pt \
  --data-dir data \
  --epochs 20 \
  --batch-size 16
```

Key options:
- `--freeze-backbone`: Freeze pretrained weights (default: True)
- `--balanced-negative`: Resample negative examples each epoch to balance classes
- `--attention-head`: Use attention pooling instead of mean pooling
- `--augmentations`: Comma-separated list or "all" (e.g., `--augmentations time_stretch,pitch_shift`)
- `--sample-rate`: Audio sample rate (default: 16000)

### CNN Model

Train ResNet18 on mel-spectrograms:

```bash
./.venv/bin/python -m src.whale_id.finetune \
  --model cnn \
  --data-dir data \
  --epochs 20 \
  --batch-size 16
```

Key options:
- `--cache-dir`: Cache spectrograms for faster iteration
- `--spectrogram-config`: Path to YAML config for spectrogram parameters

## Configuration via YAML

Create a `config.yaml`:

```yaml
# Common
data_dir: data
epochs: 20
batch_size: 16
workers: 4
wandb: true

# BEATs specific
checkpoint_path: models/BEATs_iter3_plus_AS2M.pt
freeze_backbone: false
lr_head: 1e-3
lr_backbone: 1e-5
balanced_negative: true
augmentations: time_stretch,pitch_shift

# CNN specific
spectrogram:
  type: mel
  sample_rate: 2000
  n_fft: 256
  hop_length: 32
  n_mels: 64
  top_db: 80.0
cache_dir: cache/spectrograms
```

Then run:

```bash
./.venv/bin/python -m src.whale_id.finetune \
  --model beats \
  --config config.yaml
```

## Training

Both models log metrics to W&B by default:
- **val_auc**: ROC AUC on validation set
- **val_pr_auc**: PR AUC (default optimization metric)
- **val_precision, val_recall**: At threshold 0.5
- **Confusion matrix**: Visualized in W&B

Checkpoints are saved to `checkpoints/` when PR AUC improves. Best checkpoint format:
```
epoch-001_val_pr_auc-0.850.pt
```

### Class Imbalance Handling

The training loop addresses the 88:12 class imbalance via:
1. **BCEWithLogitsLoss with pos_weight**: Upweights positive examples
2. **Balanced sampling (optional)**: `--balanced-negative` resamples negatives each epoch to match positive count

## Evaluation

Evaluation happens during training on the validation set. Metrics computed:
- **ROC AUC**: `fpr, tpr, _ = metrics.roc_curve(...); auc = metrics.auc(fpr, tpr)`
- **PR AUC**: Precision-recall curve integration
- **Confusion matrix**: At threshold 0.5

For test set predictions, load a checkpoint and run inference on unlabeled audio files.

## Advanced Features

### BEATs Augmentations

Available augmentations (passed via `--augmentations`):
- `time_stretch`: Speed variation
- `pitch_shift`: Pitch transposition
- `mixup`: Mix positive examples with background noise
- `all`: Enable all augmentations

Example:
```bash
./.venv/bin/python -m src.whale_id.finetune \
  --model beats \
  --augmentations all \
  --attention-head
```

### Differential Learning Rates

For BEATs with unfrozen backbone:
- Backbone: `--lr-backbone 1e-5` (default, slow learning)
- Head: `--lr-head 1e-3` (default, fast learning)

This prevents destroying pretrained features while adapting the classifier head.

### Spectrogram Caching

For CNN training, cache computed spectrograms to avoid I/O overhead:

```bash
./.venv/bin/python -m src.whale_id.finetune \
  --model cnn \
  --cache-dir cache/spectrograms
```

First epoch computes and caches; subsequent epochs read from disk (~10x faster).

### Overfit Test (BEATs only)

Verify model implementation by overfitting 4 examples (2 pos + 2 neg):

```bash
./.venv/bin/python -m src.whale_id.finetune \
  --model beats \
  --overfit
```

Should converge to near-zero loss. Useful for debugging training loop issues.

## Example Usage

See [example_usage.py](example_usage.py) for dataset API:

```bash
./.venv/bin/python example_usage.py
```

This demonstrates:
- Loading spectrograms with different configurations (mel, STFT, CQT)
- Computing class weights for imbalanced data
- Using the caching system

## Project Structure

```
src/whale_id/
├── finetune.py       # Training loops, models, CLI
├── beats_dataset.py  # BEATs-specific dataset loading
├── dataset.py        # Spectrogram dataset (CNN)
└── preprocess.py     # Audio loading, spectrogram computation
```

## Requirements

See [pyproject.toml](pyproject.toml) for full dependency list. Key packages:
- **torch, torchaudio**: Model training and audio I/O
- **librosa**: Audio processing
- **scikit-learn**: Metrics computation
- **wandb**: Experiment tracking
- **tqdm**: Progress bars

## Notes

- **Data Directory**: Must contain exactly `{train,val,test}2/` subdirectories.
- **Git Hash**: Training logs automatically record the current commit hash for reproducibility.
- **W&B Disabled**: Pass `--wandb false` to skip logging (useful for debugging).

## References

- BEATs: https://github.com/microsoft/unilm/tree/master/beats
- Right Whale Acoustics Challenge: https://www.drivendata.org/competitions/90/
