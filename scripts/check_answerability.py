#!/usr/bin/env python3
"""Exercise the actual BM25 evidence UI backend with diverse NASA questions.

These are practical smoke checks, not a statistically valid answer-quality test.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nasa_explorer.answering import evidence_only_answer
from nasa_explorer.corpus import load_documents
from nasa_explorer.preprocessing import build_passages
from nasa_explorer.retrieval import BM25Retriever


def read_cases(filename: str) -> list[dict]:
    with (ROOT / filename).open("r", encoding="utf-8") as handle:
        return [json.loads(row) for row in handle if row.strip()]


def main() -> int:
    passages = build_passages(load_documents(ROOT))
    search = BM25Retriever(passages)
    positives = read_cases("data/evaluation/dev_queries.jsonl")
    negatives = read_cases("data/evaluation/negative_queries.jsonl")
    supported = 0
    unsupported = 0

    for item in positives:
        hits = search.search(item["query"], top_k=5)
        response = evidence_only_answer(item["query"], hits)
        if response["mode"] == "evidence-only":
            supported += 1
        else:
            print("Potential false abstention:", item["query"])

    for item in negatives:
        hits = search.search(item["query"], top_k=5)
        response = evidence_only_answer(item["query"], hits)
        abstained = response["mode"] == "insufficient-evidence"
        unsupported += int(abstained)
        print(
            ("ABSTAIN" if abstained else "REVIEW") + ":",
            item["query"],
            "=>",
            response["sources"][0]["title"] if response["sources"] else "no source returned",
        )

    print(json.dumps({
        "positive_queries": len(positives),
        "evidence_displayed_for_positives": supported,
        "negative_queries": len(negatives),
        "abstained_for_negatives": unsupported,
        "warning": "Not validated accuracy. Questions and labels are provisional.",
    }, indent=2))
    if supported != len(positives) or unsupported != len(negatives):
        print("Smoke regression failure: investigate query relevance/abstention.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
