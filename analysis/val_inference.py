"""Inference on validation set with best checkpoint.

Saves per-file (label, score) to analysis/val_predictions.npz
and prints summary statistics.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn import metrics
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from beats.BEATs import BEATs, BEATsConfig
from whale_id.beats_dataset import BEATsWhaleDataset
from whale_id.beats_finetune import BEATsClassifier


CKPT = "checkpoints/beats/rosy-firebrand-16_beats_epoch_017.pt.pt"
BASE = "models/BEATs_iter3_plus_AS2M.pt"
DATA = "data"
OUT = Path("analysis/val_predictions.npz")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}, ckpt={CKPT}")

    model = BEATsClassifier(BASE, freeze_backbone=True).to(device).eval()
    state = torch.load(CKPT, weights_only=False, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    print(f"loaded epoch {state['epoch']}, ckpt auc {state['auc']:.4f}")

    ds = BEATsWhaleDataset(data_dir=DATA, split="val")
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

    all_logits, all_labels = [], []
    with torch.no_grad():
        for wf, y in tqdm(loader, desc="val"):
            logits = model(wf.to(device)).squeeze(1)
            all_logits.append(logits.cpu().numpy())
            all_labels.append(y.numpy())

    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels).astype(int)
    probs = 1.0 / (1.0 + np.exp(-logits))
    paths = np.array([str(p) for p in ds.audio_files])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, paths=paths, labels=labels, logits=logits, probs=probs)
    print(f"saved {OUT}")

    fpr, tpr, _ = metrics.roc_curve(labels, probs, pos_label=1)
    auc = metrics.auc(fpr, tpr)
    p, r, _ = metrics.precision_recall_curve(labels, probs, pos_label=1)
    pr_auc = metrics.auc(r, p)
    print(f"AUC={auc:.4f}  PR-AUC={pr_auc:.4f}")
    print(f"pos={int(labels.sum())}  neg={int((labels == 0).sum())}")

    # Score distribution by class
    for name, mask in [("pos", labels == 1), ("neg", labels == 0)]:
        pp = probs[mask]
        print(f"  {name}: n={len(pp)} mean={pp.mean():.3f} med={np.median(pp):.3f} "
              f"q10={np.quantile(pp, .1):.3f} q90={np.quantile(pp, .9):.3f}")


if __name__ == "__main__":
    main()
