#!/usr/bin/env python3
"""Interactive CLI entry point for source-grounded BM25 passage search."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nasa_explorer.corpus import load_documents
from nasa_explorer.preprocessing import build_passages
from nasa_explorer.retrieval import BM25Retriever


def load_passages(root: Path) -> list[dict]:
    filename = root / "data" / "derived" / "passages.jsonl"
    if filename.is_file():
        with filename.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    return build_passages(load_documents(root))


def main() -> int:
    parser = argparse.ArgumentParser(description="Search NASA passage corpus with BM25")
    parser.add_argument("query", nargs="+", help="question or search words")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    passages = load_passages(args.root.resolve())
    hits = BM25Retriever(passages).search(" ".join(args.query), top_k=args.top)

    if not hits:
        print("No keyword matches found in this NASA corpus.")
        return 0
    for position, hit in enumerate(hits, start=1):
        print(f"\n{position}. {hit['title']} | {hit['category']} | BM25 {hit['score']:.3f}")
        print(hit["text"][:280].replace("\n", " ") + ("..." if len(hit["text"]) > 280 else ""))
        print("NASA source:", hit["source_url"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
