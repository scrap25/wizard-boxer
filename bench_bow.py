"""Benchmark a saved BoW pipeline: load time and per-document latency.

Usage:
    python bench_bow.py MODEL_DIR [MODEL_DIR ...]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib

SAMPLE = ("The committee reviewed the proposal and concluded that the "
          "method, while promising, requires further validation before "
          "deployment in production systems. ") * 20


def bench(model_dir: Path) -> None:
    t0 = time.perf_counter()
    pipe = joblib.load(model_dir / "pipeline.joblib")
    load_s = time.perf_counter() - t0
    size_mb = (model_dir / "pipeline.joblib").stat().st_size / 1e6
    # Warm up, then time 50 documents.
    pipe.predict_proba([SAMPLE])
    t0 = time.perf_counter()
    for _ in range(50):
        pipe.predict_proba([SAMPLE])
    per_doc_ms = (time.perf_counter() - t0) / 50 * 1000
    print(f"{model_dir.name}: size={size_mb:.2f} MB load={load_s:.2f}s "
          f"per_doc={per_doc_ms:.1f} ms")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        bench(Path(arg))
