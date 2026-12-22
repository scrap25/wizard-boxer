"""Score a local BoW pipeline on a dev slice.

Usage:
    python score_local_bow.py MODEL_DIR HUMAN_JSONL MIRRORS_JSONL [--n 500]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "standalone"))
from data_utils import load_jsonl  # noqa: E402


def auc(h: np.ndarray, m: np.ndarray) -> float:
    order = np.argsort(np.concatenate([h, m]), kind="mergesort")
    ranks = np.empty(len(order), dtype=float)
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[len(h):].sum() - len(m) * (len(m) + 1) / 2) / (len(h) * len(m)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("human", type=Path)
    ap.add_argument("mirrors", type=Path)
    ap.add_argument("--n", type=int, default=500)
    args = ap.parse_args()

    pipe = joblib.load(args.model_dir / "pipeline.joblib")
    human = [r["text"] for r in load_jsonl(args.human, limit=args.n, collapse_whitespace=True)]
    mirrors = [r["text"] for r in load_jsonl(args.mirrors, limit=args.n, collapse_whitespace=True)]
    hs = pipe.predict_proba(human)[:, 1]
    ms = pipe.predict_proba(mirrors)[:, 1]
    print(f"{args.model_dir.name}: human={len(human)} mirrors={len(mirrors)} "
          f"auc={auc(hs, ms):.4f} fpr@0.5={float((hs >= 0.5).mean()):.4f} "
          f"recall@0.5={float((ms >= 0.5).mean()):.4f}")


if __name__ == "__main__":
    main()
