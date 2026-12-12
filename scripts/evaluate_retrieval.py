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
from nasa_explorer.semantic import DEFAULT_MODEL, SemanticRetriever
from nasa_explorer.hybrid import HybridRetriever
from search_corpus import load_passages


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate NASA BM25 retrieval")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--method", choices=["bm25", "semantic", "hybrid"], default="bm25")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=Path, default=Path("data/evaluation/seed_queries.jsonl"))
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / args.seed).open("r", encoding="utf-8") as handle:
        cases = [json.loads(line) for line in handle if line.strip()]
    valid_files = {passage["file"] for passage in load_passages(root)}
    for case in cases:
        if not set(case["relevant_files"]).issubset(valid_files):
            raise ValueError(f"Unknown relevance label in question: {case['query']}")
    passages = load_passages(root)
    bm25 = BM25Retriever(passages)
    if args.method == "bm25":
        retriever = bm25
    else:
        semantic = SemanticRetriever.from_pretrained(
            passages,
            cache_path=root / "data" / "derived" / "semantic_vectors.json",
            model_name=args.model,
        )
        retriever = semantic if args.method == "semantic" else HybridRetriever(bm25, semantic)
    results = evaluate_labeled_queries(retriever, cases, top_k=args.top)
    results["method"] = args.method
    results["dataset"] = str(args.seed)
    results["warning"] = (
        "Provisional source-labeled questions; relevance labels are not exhaustive. "
        "Do not treat these scores as validated real-world search accuracy."
    )
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
