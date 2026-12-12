#!/usr/bin/env python3
"""Small reproducible end-to-end answer-quality regression check.

Cases were authored during development and are NOT an independent benchmark.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nasa_explorer.answering import evidence_only_answer, research_order
from nasa_explorer.corpus import load_documents
from nasa_explorer.curated import load_curated_passages
from nasa_explorer.history import historical_research_order_answer
from nasa_explorer.preprocessing import build_passages
from nasa_explorer.retrieval import BM25Retriever


def run_cases() -> int:
    reviewed = load_curated_passages(ROOT)
    documents = load_documents(ROOT)
    retriever = BM25Retriever(build_passages(documents) + reviewed)
    filename = ROOT / "data" / "evaluation" / "answer_quality_cases.jsonl"
    with filename.open("r", encoding="utf-8") as handle:
        cases = [json.loads(line) for line in handle if line.strip()]

    passed = 0
    for case in cases:
        question = case["question"]
        if research_order(question) is not None:
            response = historical_research_order_answer(question, reviewed)
        else:
            hits = retriever.search(
                question,
                top_k=15 if question.casefold().startswith("when ") else 5,
            )
            response = evidence_only_answer(question, hits)
        ok = (
            response["mode"] == case["expected_mode"]
            and case["must_contain"].casefold() in response["answer"].casefold()
            and case["must_not_contain"].casefold() not in response["answer"].casefold()
        )
        print(("PASS" if ok else "FAIL") + " | " + question + " | " + response["mode"])
        if not ok:
            print("  Response:", response["answer"][:450])
        passed += int(ok)
    print(f"Answer regressions passed: {passed}/{len(cases)}")
    print("These are development cases, not unbiased chatbot accuracy.")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(run_cases())
