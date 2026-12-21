"""Batch-score a folder of documents with Wizard Boxer.

Usage:
    python batch_score.py FOLDER [--model bow|neural|both] [--out results.csv]

Scans FOLDER (non-recursive) for .txt/.md/.pdf/.docx files, scores each
document with the same windowing and k2 aggregation as standalone/predict.py,
and writes one CSV row per file.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "standalone"))
from predict import DEFAULT_CACHE_DIR, aggregate_windows, resolve_threshold, score_bow, score_neural  # noqa: E402
from data_utils import make_windows, normalize_text  # noqa: E402

SUFFIXES = {".txt", ".md", ".pdf", ".docx"}


def read_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".txt", ".md"):
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        from pypdf import PdfReader
        return "\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
    if suffix == ".docx":
        from docx import Document
        return "\n".join(p.text for p in Document(str(path)).paragraphs)
    raise ValueError(f"unsupported suffix: {suffix}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, help="Folder containing documents to score")
    ap.add_argument("--model", choices=["bow", "neural", "both"], default="both")
    ap.add_argument("--out", type=Path, default=Path("results.csv"))
    ap.add_argument("--operating-point", default="fpr_0.001")
    args = ap.parse_args()

    files = sorted(p for p in args.folder.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)
    if not files:
        print(f"no scorable files in {args.folder}")
        return

    rows = []
    for path in files:
        raw = read_text(path)
        base = normalize_text(raw, collapse_whitespace=True)
        wins = [w[2] for w in make_windows(base)]
        row = {"file": path.name, "words": len(base.split()), "windows": len(wins)}
        if args.model in ("bow", "both"):
            scores, meta = score_bow(wins, "v3", DEFAULT_CACHE_DIR)
            thr = resolve_threshold(meta, args.operating_point, None)
            agg = aggregate_windows(scores, thr, "k2")
            row.update(bow_p=agg["p_ai"], bow_verdict=agg["verdict"])
        if args.model in ("neural", "both"):
            scores, meta = score_neural(wins, "v3", DEFAULT_CACHE_DIR, "cpu")
            thr = resolve_threshold(meta, args.operating_point, None)
            agg = aggregate_windows(scores, thr, "k2")
            row.update(neural_p=agg["p_ai"], neural_verdict=agg["verdict"])
        rows.append(row)
        print(row)

    fields = ["file", "words", "windows", "bow_p", "bow_verdict", "neural_p", "neural_verdict"]
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
