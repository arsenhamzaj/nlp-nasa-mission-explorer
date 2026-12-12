"""Small, explicitly reviewed NASA facts that supplement the original corpus.

Reviewed entries are NOT represented as part of the 150 collected NASA articles.
Each entry cites an original NASA Science page and stays distinguishable from
the original corpus for audits and evaluations.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse

TRUSTED_NASA_HOSTS = frozenset({"science.nasa.gov", "www.nasa.gov"})


def load_curated_passages(root: Path) -> list[dict]:
    path = Path(root) / "data" / "curated" / "verified_facts.jsonl"
    if not path.exists():
        return []
    entries: list[dict] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            entry = json.loads(line)
            required = {"id", "title", "category", "text", "source_url", "reviewed_on"}
            if not required.issubset(entry):
                raise ValueError(f"Missing curated fact fields on line {line_number}")
            item_id = entry["id"]
            if not isinstance(item_id, str) or not item_id or item_id in seen_ids:
                raise ValueError(f"Invalid or duplicate curated fact ID on line {line_number}")
            for key in ("title", "text", "category", "reviewed_on"):
                if not isinstance(entry[key], str) or not entry[key].strip():
                    raise ValueError(f"Invalid curated fact {key} on line {line_number}")
            url = urlparse(entry["source_url"])
            if url.scheme != "https" or url.hostname not in TRUSTED_NASA_HOSTS:
                raise ValueError(f"Curated fact source is not an approved official NASA domain on line {line_number}")
            seen_ids.add(item_id)
            entries.append({
                "passage_id": f"curated:{item_id}",
                "document_id": f"curated:{item_id}",
                "file": f"curated:{item_id}",
                "title": entry["title"],
                "category": entry["category"],
                "source_url": entry["source_url"],
                "text": entry["text"],
                "curated": True,
                "reviewed_on": entry["reviewed_on"],
            })
    return entries
