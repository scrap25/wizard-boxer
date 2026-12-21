"""Calibrate FPR thresholds on a dev sample.

Usage:
    python calibrate.py --human dev_human.jsonl --mirrors dev_mirrors.jsonl [--n 500] [--model bow]

Scores up to N human and N mirror documents (single window, truncated
protocol of the training scripts) and prints thresholds for target FPRs
plus recall at each threshold.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "standalone"))
from predict import DEFAULT_CACHE_DIR, score_bow, score_neural  # noqa: E402
from data_utils import calibrate_thresholds, load_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--human", type=Path, required=True)
    ap.add_argument("--mirrors", type=Path, required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--model", choices=["bow", "neural"], default="bow")
    args = ap.parse_args()

    human = [r["text"] for r in load_jsonl(args.human, limit=args.n, mask_digits=True, collapse_whitespace=True)]
    mirrors = [r["text"] for r in load_jsonl(args.mirrors, limit=args.n, mask_digits=True, collapse_whitespace=True)]
    print(f"human={len(human)} mirrors={len(mirrors)} model={args.model}")

    if args.model == "bow":
        h_scores, _ = score_bow(human, "v3", DEFAULT_CACHE_DIR)
        m_scores, _ = score_bow(mirrors, "v3", DEFAULT_CACHE_DIR)
    else:
        h_scores, _ = score_neural(human, "v3", DEFAULT_CACHE_DIR, "cpu")
        m_scores, _ = score_neural(mirrors, "v3", DEFAULT_CACHE_DIR, "cpu")

    h = np.array(h_scores)
    m = np.array(m_scores)
    thrs = calibrate_thresholds(h)
    for key, thr in thrs.items():
        fpr = float((h >= thr).mean())
        rec = float((m >= thr).mean())
        print(f"{key}: thr={thr:.4f} dev_fpr={fpr:.4f} recall={rec:.4f}")
    # AUC by rank statistic
    order = np.argsort(np.concatenate([h, m]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    auc = (ranks[len(h):].sum() - len(m) * (len(m) + 1) / 2) / (len(h) * len(m))
    print(f"dev_auc={auc:.4f}")


if __name__ == "__main__":
    main()
