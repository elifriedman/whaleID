"""Analyze validation errors: distribution, by-day grouping, audio characteristics."""
import re
import sys
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
from sklearn import metrics
from tqdm import tqdm

DATA = np.load("analysis/val_predictions.npz", allow_pickle=True)
paths = DATA["paths"]
labels = DATA["labels"].astype(int)
probs = DATA["probs"]

print(f"=== Val set ===  total={len(labels)}  pos={int(labels.sum())}  neg={int((labels==0).sum())}")

# Optimal F1 threshold from PR curve
p, r, thr = metrics.precision_recall_curve(labels, probs, pos_label=1)
f1 = 2 * p * r / (p + r + 1e-9)
best = int(np.nanargmax(f1[:-1]))
best_thr = thr[best]
print(f"Best F1 threshold = {best_thr:.3f}  prec={p[best]:.3f}  rec={r[best]:.3f}  f1={f1[best]:.3f}")

# Error sets at default 0.5 and optimal threshold
for label, th in [("@0.5", 0.5), (f"@best({best_thr:.2f})", best_thr)]:
    pred = (probs >= th).astype(int)
    fn = (pred == 0) & (labels == 1)
    fp = (pred == 1) & (labels == 0)
    tp = (pred == 1) & (labels == 1)
    tn = (pred == 0) & (labels == 0)
    print(f"\n--- {label} ---")
    print(f"  TP={tp.sum()}  FN={fn.sum()}  FP={fp.sum()}  TN={tn.sum()}")
    print(f"  precision={tp.sum()/max(1,(tp.sum()+fp.sum())):.3f} recall={tp.sum()/max(1,(tp.sum()+fn.sum())):.3f}")

# ---------- Score histogram ----------
print("\n=== Score histogram (10 bins, [0,1]) ===")
print(f"{'bin':<14}{'#pos':>8}{'#neg':>8}{'pos_frac':>10}")
edges = np.linspace(0, 1, 11)
for i in range(10):
    lo, hi = edges[i], edges[i+1]
    m = (probs >= lo) & (probs < hi if i < 9 else probs <= hi)
    np_, nn_ = int(((labels == 1) & m).sum()), int(((labels == 0) & m).sum())
    tot = np_ + nn_
    frac = np_ / tot if tot else 0
    print(f"[{lo:.2f},{hi:.2f}) {np_:>7d} {nn_:>7d} {frac:>9.3f}")

# ---------- Confident errors ----------
print("\n=== Most-confident false negatives (positives scored low) ===")
pos_mask = labels == 1
neg_mask = labels == 0
sorted_pos = np.argsort(probs[pos_mask])
pos_paths = paths[pos_mask]; pos_probs = probs[pos_mask]
for i in sorted_pos[:15]:
    print(f"  prob={pos_probs[i]:.3f}  {Path(pos_paths[i]).name}")

print(f"\n  # positives with prob < 0.1: {(pos_probs < 0.1).sum()} / {len(pos_probs)}")
print(f"  # positives with prob < 0.3: {(pos_probs < 0.3).sum()} / {len(pos_probs)}")

print("\n=== Most-confident false positives (negatives scored high) ===")
sorted_neg = np.argsort(probs[neg_mask])[::-1]
neg_paths = paths[neg_mask]; neg_probs = probs[neg_mask]
for i in sorted_neg[:15]:
    print(f"  prob={neg_probs[i]:.3f}  {Path(neg_paths[i]).name}")

print(f"\n  # negatives with prob > 0.9: {(neg_probs > 0.9).sum()} / {len(neg_probs)}")
print(f"  # negatives with prob > 0.5: {(neg_probs > 0.5).sum()} / {len(neg_probs)}")

# ---------- By-day grouping ----------
# Filename: YYYYMMDD_HHMMSS_..._TRAINnnnn_L.aif
def parse_day(p):
    m = re.match(r"(\d{8})_", Path(p).name)
    return m.group(1) if m else "unknown"

by_day = defaultdict(lambda: {"pos": [], "neg": []})
for p, l, pr in zip(paths, labels, probs):
    by_day[parse_day(p)]["pos" if l == 1 else "neg"].append(pr)

print("\n=== Per-day metrics ===")
print(f"{'day':<10}{'n_pos':>7}{'n_neg':>7}{'auc':>8}{'pr_auc':>8}{'pos_mean':>10}{'neg_mean':>10}")
day_aucs = []
for day in sorted(by_day):
    pos = np.array(by_day[day]["pos"])
    neg = np.array(by_day[day]["neg"])
    n_pos, n_neg = len(pos), len(neg)
    if n_pos < 5 or n_neg < 5:
        continue
    yy = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
    ss = np.concatenate([pos, neg])
    fpr_d, tpr_d, _ = metrics.roc_curve(yy, ss)
    auc_d = metrics.auc(fpr_d, tpr_d)
    p_d, r_d, _ = metrics.precision_recall_curve(yy, ss)
    pr_d = metrics.auc(r_d, p_d)
    day_aucs.append((day, auc_d, pr_d, n_pos, n_neg))
    print(f"{day:<10}{n_pos:>7d}{n_neg:>7d}{auc_d:>8.3f}{pr_d:>8.3f}{pos.mean():>10.3f}{neg.mean():>10.3f}")

# ---------- Audio characteristics of FN vs TP ----------
print("\n=== Audio stats: FN (missed pos) vs TP (caught pos) ===")
TARGET_SR = 16000
TARGET_SAMPLES = 32000
np.random.seed(0)


def audio_features(path):
    try:
        a, sr = librosa.load(path, sr=None, dtype="float32")
        if a.ndim > 1: a = a[:, 0]
        if sr != TARGET_SR:
            a16 = librosa.resample(a, orig_sr=sr, target_sr=TARGET_SR)
        else:
            a16 = a
        if len(a16) < TARGET_SAMPLES:
            a16 = np.pad(a16, (0, TARGET_SAMPLES - len(a16)))
        else:
            a16 = a16[:TARGET_SAMPLES]
        # RMS, peak, spectral centroid (at original SR, since whale call is ~50-300 Hz)
        rms = np.sqrt(np.mean(a16**2))
        peak = np.max(np.abs(a16))
        # Spectral centroid below 1kHz (where whale energy lives)
        S = np.abs(np.fft.rfft(a16))**2
        freqs = np.fft.rfftfreq(len(a16), 1/TARGET_SR)
        # Energy in 50-500 Hz band (whale upcall range)
        whale_band = (freqs >= 50) & (freqs <= 500)
        other_band = (freqs > 500)
        e_whale = float(S[whale_band].sum())
        e_other = float(S[other_band].sum())
        sw_ratio = e_whale / (e_whale + e_other + 1e-12)
        return dict(rms=rms, peak=peak, whale_band_ratio=sw_ratio,
                    whale_energy=e_whale, other_energy=e_other,
                    duration=len(a) / sr)
    except Exception as e:
        return None


def sample_stats(pred_paths, scores, n=80):
    """Sample n files, compute features, return summary."""
    idx = np.random.choice(len(pred_paths), size=min(n, len(pred_paths)), replace=False)
    feats = []
    for i in tqdm(idx, desc="audio feats", leave=False):
        f = audio_features(pred_paths[i])
        if f is not None:
            f["prob"] = scores[i]
            feats.append(f)
    if not feats: return {}
    keys = ["rms", "peak", "whale_band_ratio", "duration"]
    out = {}
    for k in keys:
        vals = np.array([f[k] for f in feats])
        out[k] = (vals.mean(), vals.std(), np.median(vals))
    return out, feats


# Apply at best threshold
pred = (probs >= best_thr).astype(int)
fn_idx = np.where((pred == 0) & (labels == 1))[0]
tp_idx = np.where((pred == 1) & (labels == 1))[0]
fp_idx = np.where((pred == 1) & (labels == 0))[0]
tn_idx = np.where((pred == 0) & (labels == 0))[0]
print(f"FN n={len(fn_idx)}  TP n={len(tp_idx)}  FP n={len(fp_idx)}  TN n={len(tn_idx)}")

fn_stats, fn_feats = sample_stats(paths[fn_idx], probs[fn_idx], n=120)
tp_stats, tp_feats = sample_stats(paths[tp_idx], probs[tp_idx], n=120)
fp_stats, fp_feats = sample_stats(paths[fp_idx], probs[fp_idx], n=120)
tn_stats, tn_feats = sample_stats(paths[tn_idx], probs[tn_idx], n=120)

print(f"\n{'metric':<22}{'FN':>14}{'TP':>14}{'FP':>14}{'TN':>14}")
for k in ["rms", "peak", "whale_band_ratio", "duration"]:
    print(f"{k:<22}{fn_stats[k][0]:>8.4f}±{fn_stats[k][1]:<5.3f}"
          f"{tp_stats[k][0]:>8.4f}±{tp_stats[k][1]:<5.3f}"
          f"{fp_stats[k][0]:>8.4f}±{fp_stats[k][1]:<5.3f}"
          f"{tn_stats[k][0]:>8.4f}±{tn_stats[k][1]:<5.3f}")

# Duration analysis - how many positives are < 2s?
print("\n=== Duration distribution ===")
print(f"FN durations: min={min(f['duration'] for f in fn_feats):.2f}s "
      f"max={max(f['duration'] for f in fn_feats):.2f}s")
print(f"TP durations: min={min(f['duration'] for f in tp_feats):.2f}s "
      f"max={max(f['duration'] for f in tp_feats):.2f}s")

# Save analysis artifacts
np.savez("analysis/error_features.npz",
         fn_feats=np.array(fn_feats, dtype=object),
         tp_feats=np.array(tp_feats, dtype=object),
         fp_feats=np.array(fp_feats, dtype=object),
         tn_feats=np.array(tn_feats, dtype=object),
         best_thr=best_thr)
print("\nsaved analysis/error_features.npz")
