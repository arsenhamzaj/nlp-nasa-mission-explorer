#!/usr/bin/env python3
"""Audit and prepare source-linked NASA passages without modifying originals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nasa_explorer.corpus import audit_documents, load_documents
from nasa_explorer.curated import load_curated_passages
from nasa_explorer.preprocessing import KNOWN_FOOTER, build_passages


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and prepare NASA corpus passages")
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    parser.add_argument("--max-words", type=int, default=180, help="maximum passage length")
    args = parser.parse_args()

    root = args.root.resolve()
    documents = load_documents(root)
    report = audit_documents(documents)
    curated = load_curated_passages(root)
    passages = build_passages(documents, max_words=args.max_words) + curated
    report["known_footer_trims_in_derived_index"] = sum(bool(KNOWN_FOOTER.search(doc.text)) for doc in documents)
    report["passage_count"] = len(passages)
    report["curated_fact_passages"] = len(curated)
    report["passage_max_words"] = args.max_words

    output_dir = root / "data" / "derived"
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "passages.jsonl").open("w", encoding="utf-8") as handle:
        for passage in passages:
            handle.write(json.dumps(passage, ensure_ascii=False) + "\n")
    (output_dir / "audit_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Validated NASA documents: {len(documents)}")
    print(f"Prepared source-linked passages (including {len(curated)} curated): {len(passages)}")
    print(f"Quality review flags: {len(report['review_flags'])}")
    print(f"Known navigation footers trimmed in derived index: {report['known_footer_trims_in_derived_index']}")
    print(f"Saved derived files in: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
