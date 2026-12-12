#!/usr/bin/env python3
"""Evaluate passage search against explicitly labeled, provisional seed queries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nasa_explorer.retrieval import BM25Retriever, evaluate_labeled_queries
from search_corpus import load_passages


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate NASA BM25 retrieval")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--seed", type=Path, default=Path("data/evaluation/seed_queries.jsonl"))
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / args.seed).open("r", encoding="utf-8") as handle:
        cases = [json.loads(line) for line in handle if line.strip()]
    valid_files = {passage["file"] for passage in load_passages(root)}
    for case in cases:
        if not set(case["relevant_files"]).issubset(valid_files):
            raise ValueError(f"Unknown relevance label in question: {case['query']}")
    results = evaluate_labeled_queries(BM25Retriever(load_passages(root)), cases, top_k=args.top)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
