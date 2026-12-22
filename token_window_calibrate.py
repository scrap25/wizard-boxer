"""Compare window aggregation rules under token windows.

Usage:
    python token_window_calibrate.py --human dev.jsonl --mirrors dev_edit.jsonl [--n 200]

Scores each document with 512-token windows (448 stride) on the neural
model, then reports AUC and recall for three aggregation rules:
k2 (2nd highest on 3+ windows, else max), max, and mean.

All windows from all documents are flattened and scored in large chunks,
so score_neural reloads the model only once per chunk instead of once
per document.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

CHUNK_WINDOWS = 512


def token_windows(text: str, tok) -> list[str]:
    ids = tok(text)["input_ids"]
    if len(ids) <= 512:
        return [text]
    starts = list(range(0, len(ids) - 512 + 1, 448))
    if starts[-1] + 512 < len(ids):
        starts.append(len(ids) - 512)
    return [tok.decode(ids[st:st + 512], skip_special_tokens=True) for st in starts]


def aggregate(scores: list[float], rule: str) -> float:
    s = sorted(scores, reverse=True)
    if rule == "max":
        return s[0]
    if rule == "k2":
        return s[1] if len(s) >= 3 else s[0]
    return sum(scores) / len(scores)


def auc(h: np.ndarray, m: np.ndarray) -> float:
    all_scores = np.concatenate([h, m])
    order = np.argsort(all_scores, kind="mergesort")
    ranks = np.empty(len(all_scores), dtype=float)
    sorted_scores = all_scores[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[len(h):].sum() - len(m) * (len(m) + 1) / 2) / (len(h) * len(m)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--human", type=Path, required=True)
    ap.add_argument("--mirrors", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).parent / "standalone"))
    from predict import DEFAULT_CACHE_DIR, score_neural
    from data_utils import calibrate_thresholds, load_jsonl

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base", local_files_only=True)

    human = [r["text"] for r in load_jsonl(args.human, limit=args.n, collapse_whitespace=True)]
    mirrors = [r["text"] for r in load_jsonl(args.mirrors, limit=args.n, collapse_whitespace=True)]
    print(f"human={len(human)} mirrors={len(mirrors)}", flush=True)

    flat: list[str] = []
    spans: list[tuple[str, int, int]] = []
    for label, docs in (("human", human), ("mirrors", mirrors)):
        multi = 0
        for doc in docs:
            wins = token_windows(doc, tok)
            multi += len(wins) > 1
            spans.append((label, len(flat), len(flat) + len(wins)))
            flat.extend(wins)
        print(f"{label}: {multi}/{len(docs)} docs have >1 token window", flush=True)
    print(f"total windows={len(flat)}; scoring in chunks of {CHUNK_WINDOWS}", flush=True)

    t0 = time.time()
    flat_scores: list[float] = []
    for i in range(0, len(flat), CHUNK_WINDOWS):
        chunk = flat[i:i + CHUNK_WINDOWS]
        scores, _ = score_neural(chunk, "v3", DEFAULT_CACHE_DIR, "cpu")
        flat_scores.extend(scores)
        print(f"  windows {min(i + CHUNK_WINDOWS, len(flat))}/{len(flat)} elapsed={time.time() - t0:.0f}s", flush=True)

    doc_scores: dict[str, dict[str, list[float]]] = {
        "human": {"k2": [], "max": [], "mean": []},
        "mirrors": {"k2": [], "max": [], "mean": []},
    }
    for label, start, end in spans:
        wins = flat_scores[start:end]
        for rule in doc_scores[label]:
            doc_scores[label][rule].append(aggregate(wins, rule))

    for rule in ("k2", "max", "mean"):
        ha = np.array(doc_scores["human"][rule])
        ma = np.array(doc_scores["mirrors"][rule])
        thr_001 = calibrate_thresholds(ha)["fpr_0.01"]
        print(f"{rule}: auc={auc(ha, ma):.4f} thr0.5 fpr={float((ha >= 0.5).mean()):.4f} recall={float((ma >= 0.5).mean()):.4f} | fpr_0.01 thr={thr_001:.4f} recall={float((ma >= thr_001).mean()):.4f}")
    print("note: n=200 cannot estimate an fpr_0.001 threshold; compare rules by AUC and fpr_0.01 recall.")


if __name__ == "__main__":
    main()
