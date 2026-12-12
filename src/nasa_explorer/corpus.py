"""Load and validate the original NASA corpus without modifying it."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlparse
import re


CATEGORIES = frozenset({
    "missions", "destinations", "discoveries", "spacecraft", "education"
})

# These are review flags, not deletion rules: a matching sentence may be useful.
REVIEW_PATTERNS = {
    "navigation_boilerplate": re.compile(
        r"\b(?:Discover More Topics From NASA|Object Name Object Name|Read the release)\b",
        re.IGNORECASE,
    ),
    "extraction_artifacts": re.compile(r"\[(?:RI\d+|CL\([^\]]+)\]"),
}


@dataclass(frozen=True)
class SourceDocument:
    """A verified article with its provenance preserved."""

    file: str
    category: str
    title: str
    source_url: str
    text: str
    sha256: str

    @property
    def document_id(self) -> str:
        return Path(self.file).stem


def load_documents(root: Path, verify_hashes: bool = True) -> list[SourceDocument]:
    """Read metadata and original UTF-8 files, rejecting inconsistent sources.

    The collector's metadata lists the source filename and its SHA-256 hash.
    Reading by that manifest (rather than just globbing) prevents silent gaps.
    """
    root = Path(root).resolve()
    corpus_root = (root / "corpus").resolve()
    metadata_path = root / "data" / "corpus_metadata.csv"
    documents: list[SourceDocument] = []
    seen_paths: set[str] = set()
    seen_urls: set[str] = set()

    with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"file", "category", "title", "source_url", "sha256"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Corpus metadata is missing required columns")

        for row_number, row in enumerate(reader, start=2):
            relative = Path(row["file"].replace("\\", "/"))
            category = row["category"].strip()
            source_url = row["source_url"].strip()
            parts = relative.parts

            if (relative.is_absolute() or ".." in parts or len(parts) < 3
                    or parts[0] != "corpus" or parts[1] != category
                    or category not in CATEGORIES or relative.suffix != ".txt"):
                raise ValueError(f"Invalid corpus path/category on metadata row {row_number}")
            path = (root / relative).resolve()
            if not path.is_relative_to(corpus_root):
                raise ValueError(f"Corpus path escapes its directory on row {row_number}")
            parsed = urlparse(source_url)
            if parsed.scheme != "https" or parsed.hostname != "science.nasa.gov":
                raise ValueError(f"Invalid NASA source URL on metadata row {row_number}")
            normalized_path = relative.as_posix()
            if normalized_path in seen_paths or source_url in seen_urls:
                raise ValueError(f"Duplicate file or source URL on metadata row {row_number}")

            data = path.read_bytes()
            digest = sha256(data).hexdigest()
            expected_digest = row["sha256"].strip()
            if verify_hashes and digest != expected_digest:
                # On Windows, Git with core.autocrlf=true may checkout a
                # committed LF text file using CRLF. Only accept that exact
                # newline-only transformation, not arbitrary changed content.
                canonical_data = data.replace(b"\r\n", b"\n")
                if (b"\r\n" not in data
                        or sha256(canonical_data).hexdigest() != expected_digest):
                    raise ValueError(f"SHA-256 mismatch for {normalized_path}")
                data = canonical_data
                digest = expected_digest
            original_text = data.decode("utf-8")
            if not original_text.strip():
                raise ValueError(f"Empty NASA document: {normalized_path}")

            seen_paths.add(normalized_path)
            seen_urls.add(source_url)
            documents.append(SourceDocument(
                file=normalized_path,
                category=category,
                title=row["title"].strip(),
                source_url=source_url,
                text=original_text,
                sha256=digest,
            ))

    if not documents:
        raise ValueError("No NASA documents in corpus metadata")
    return documents


def audit_documents(documents: list[SourceDocument]) -> dict:
    """Create a non-destructive review report; do not silently discard text."""
    titles: dict[str, list[str]] = defaultdict(list)
    flagged: list[dict] = []
    categories = Counter(doc.category for doc in documents)

    for doc in documents:
        titles[doc.title.casefold()].append(doc.file)
        for issue, pattern in REVIEW_PATTERNS.items():
            match = pattern.search(doc.text)
            if match:
                flagged.append({
                    "file": doc.file,
                    "issue": issue,
                    "example": doc.text[max(0, match.start() - 35):match.end() + 35].replace("\n", " "),
                })

    repeated_titles = [
        {"title": key, "files": paths}
        for key, paths in sorted(titles.items())
        if len(paths) > 1
    ]
    return {
        "document_count": len(documents),
        "category_counts": dict(sorted(categories.items())),
        "word_count": sum(len(doc.text.split()) for doc in documents),
        "review_flags": flagged,
        "repeated_titles": repeated_titles,
        "note": "Flags suggest manual review; no source documents were changed or deleted.",
    }
