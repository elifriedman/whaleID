"""Deeper analysis: durations across all positives, time clustering, train-day distribution."""
import re
from collections import Counter, defaultdict
from pathlib import Path

import librosa
import numpy as np
from sklearn import metrics
from tqdm import tqdm

DATA = np.load("analysis/val_predictions.npz", allow_pickle=True)
paths = DATA["paths"]; labels = DATA["labels"].astype(int); probs = DATA["probs"]


def get_dur(p):
    return librosa.get_duration(path=p)


# ---------- 1. Duration distribution: ALL positives ----------
print("=== Duration distribution: ALL val positives ===")
pos_idx = np.where(labels == 1)[0]
durs = np.array([get_dur(paths[i]) for i in tqdm(pos_idx, desc="dur pos")])
print(f"All positives (n={len(durs)}): "
      f"min={durs.min():.2f} max={durs.max():.2f} "
      f"med={np.median(durs):.2f} mean={durs.mean():.2f}")
for thr in [0.5, 1.0, 1.5, 1.7, 1.9]:
    n = (durs < thr).sum()
    print(f"  pos with duration < {thr}s: {n} / {len(durs)} ({100*n/len(durs):.1f}%)")

# Did the model's score correlate with duration?
pos_probs = probs[pos_idx]
print("\n  prob vs duration buckets (positives):")
for lo, hi in [(0, 1.0), (1.0, 1.5), (1.5, 1.8), (1.8, 1.95), (1.95, 2.01)]:
    m = (durs >= lo) & (durs < hi)
    if m.sum() > 0:
        print(f"    dur ∈ [{lo:.2f},{hi:.2f})  n={m.sum():>4}  mean_prob={pos_probs[m].mean():.3f}  "
              f"median={np.median(pos_probs[m]):.3f}  rec@0.5={(pos_probs[m]>=0.5).mean():.3f}")

# Also negative durations for context
print("\n=== Duration distribution: ALL val negatives ===")
neg_idx = np.where(labels == 0)[0]
# Sample to save time
sample_neg = np.random.RandomState(0).choice(neg_idx, size=min(2000, len(neg_idx)), replace=False)
ndurs = np.array([get_dur(paths[i]) for i in tqdm(sample_neg, desc="dur neg")])
print(f"Sampled n={len(ndurs)}: min={ndurs.min():.2f} max={ndurs.max():.2f} med={np.median(ndurs):.2f}")
for thr in [1.0, 1.5, 1.9]:
    n = (ndurs < thr).sum()
    print(f"  neg with duration < {thr}s: {n} / {len(ndurs)} ({100*n/len(ndurs):.1f}%)")

# ---------- 2. Hour-of-day clustering ----------
print("\n=== Hour-of-day clustering on val ===")
def parse_hour(p):
    m = re.match(r"\d{8}_(\d{2})", Path(p).name)
    return int(m.group(1)) if m else -1

by_hour = defaultdict(lambda: {"pos_probs": [], "neg_probs": []})
for p, l, pr in zip(paths, labels, probs):
    h = parse_hour(p)
    by_hour[h]["pos_probs" if l == 1 else "neg_probs"].append(pr)

print(f"{'hour':>4}{'n_pos':>7}{'n_neg':>7}{'rec@.5':>9}{'pos_mean':>10}{'neg_mean':>10}{'fp@.5':>9}")
for h in sorted(by_hour):
    pp = np.array(by_hour[h]["pos_probs"])
    nn = np.array(by_hour[h]["neg_probs"])
    if len(pp) == 0 and len(nn) == 0: continue
    rec = (pp >= 0.5).mean() if len(pp) else 0
    fp = (nn >= 0.5).mean() if len(nn) else 0
    print(f"{h:>4}{len(pp):>7d}{len(nn):>7d}{rec:>9.3f}{pp.mean() if len(pp) else 0:>10.3f}"
          f"{nn.mean() if len(nn) else 0:>10.3f}{fp:>9.3f}")


# ---------- 3. Train-day distribution ----------
print("\n=== Training data distribution ===")
train_files = sorted(Path("data/train2").glob("*.aif"))
print(f"Total train files: {len(train_files)}")
days = Counter()
for p in train_files:
    m = re.match(r"(\d{8})_", p.name)
    if m:
        days[m.group(1)] += 1
print("By day:")
for d in sorted(days):
    print(f"  {d}: {days[d]}")

train_pos = sorted(Path("data/train2").glob("*_1.aif"))
train_neg = sorted(Path("data/train2").glob("*_0.aif"))
pos_by_day = Counter()
neg_by_day = Counter()
for p in train_pos:
    m = re.match(r"(\d{8})_", p.name)
    if m: pos_by_day[m.group(1)] += 1
for p in train_neg:
    m = re.match(r"(\d{8})_", p.name)
    if m: neg_by_day[m.group(1)] += 1
print("By day [pos/neg]:")
for d in sorted(set(pos_by_day) | set(neg_by_day)):
    print(f"  {d}: pos={pos_by_day.get(d,0)}  neg={neg_by_day.get(d,0)}")


# Test set day distribution
print("\n=== Test data distribution ===")
test_files = sorted(Path("data/test2").glob("*.aif"))
test_days = Counter()
for p in test_files:
    m = re.match(r"(\d{8})_", p.name)
    if m: test_days[m.group(1)] += 1
print(f"Total test files: {len(test_files)}")
for d in sorted(test_days):
    print(f"  {d}: {test_days[d]}")

# Val days
print("\n=== Val data distribution ===")
val_files = sorted(Path("data/val2").glob("*.aif"))
val_days = Counter()
val_pos_days = Counter()
val_neg_days = Counter()
for p in val_files:
    m = re.match(r"(\d{8})_", p.name)
    if m:
        val_days[m.group(1)] += 1
        if p.name.endswith("_1.aif"): val_pos_days[m.group(1)] += 1
        else: val_neg_days[m.group(1)] += 1
print(f"Total val files: {len(val_files)}")
for d in sorted(val_days):
    print(f"  {d}: pos={val_pos_days.get(d,0)} neg={val_neg_days.get(d,0)}")
