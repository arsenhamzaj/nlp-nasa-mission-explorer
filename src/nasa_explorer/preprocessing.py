"""Conservative preparation of NASA text for future retrieval.

Original text is retained for answer generation. Unlike the Phase 1 exploratory
pipeline, this lexical representation does not drop negations or lemmatize names.
"""

from __future__ import annotations

import re

from .corpus import SourceDocument

# Keep names, alphanumeric identifiers, slash-separated names and hyphens.
# Examples: Mars, JWST, 3D, A-Train, X-ray, NASA's.
LEXICAL_PATTERN = re.compile(r"[\w]+(?:[-/'’][\w]+)*", re.UNICODE)
SENTENCE_BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"“(])')


def lexical_tokens(text: str) -> list[str]:
    """Case-normalize search tokens, preserving NASA identifiers and 'not'."""
    return [match.group(0).casefold() for match in LEXICAL_PATTERN.finditer(text)]


def _units(text: str, max_words: int) -> list[str]:
    """Prefer intact paragraphs/sentences; split unusually long sentences."""
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        if not paragraph:
            continue
        if len(paragraph.split()) <= max_words:
            units.append(paragraph)
            continue
        for sentence in SENTENCE_BOUNDARY.split(paragraph):
            words = sentence.split()
            if len(words) <= max_words:
                units.append(sentence)
            else:
                # A sentence without safe boundaries must still fit the index.
                for start in range(0, len(words), max_words):
                    units.append(" ".join(words[start:start + max_words]))
    return units


def split_passages(text: str, max_words: int = 180) -> list[str]:
    """Split an article into ordered passages without deleting source words.

    Text is kept readable; the original document remains authoritative.
    Short paragraphs are grouped, and long ones are split near sentences.
    """
    if max_words < 20:
        raise ValueError("max_words must be at least 20")
    chunks: list[str] = []
    current: list[str] = []
    word_count = 0
    for unit in _units(text, max_words):
        length = len(unit.split())
        if current and word_count + length > max_words:
            chunks.append("\n\n".join(current))
            current = []
            word_count = 0
        current.append(unit)
        word_count += length
    if current:
        chunks.append("\n\n".join(current))
    return chunks


# A precisely identified NASA webpage footer. Remove it only from derived
# searchable passages, never from the authoritative original .txt file.
KNOWN_FOOTER = re.compile(
    r"(?im)^[ \t]*Discover More Topics From NASA[ \t]*(?:\r?\n|$)"
)


def indexable_text(text: str) -> str:
    """Trim a known, standalone related-content footer for search indexing only."""
    footer = KNOWN_FOOTER.search(text)
    return text[:footer.start()].rstrip() if footer else text


def build_passages(documents: list[SourceDocument], max_words: int = 180) -> list[dict]:
    """Attach exact source metadata to every original-text passage."""
    passages: list[dict] = []
    for doc in documents:
        for index, passage in enumerate(split_passages(indexable_text(doc.text), max_words=max_words), start=1):
            passages.append({
                "passage_id": f"{doc.document_id}:p{index:04d}",
                "document_id": doc.document_id,
                "file": doc.file,
                "title": doc.title,
                "category": doc.category,
                "source_url": doc.source_url,
                "text": passage,
            })
    return passages
