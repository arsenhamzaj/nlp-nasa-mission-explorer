"""Optional semantic retrieval, with reproducible on-disk embedding caching.

No embedding model is trained here. A Sentence Transformers model is downloaded
only when the user explicitly selects semantic or hybrid search.
"""

from __future__ import annotations

from hashlib import sha256
import json
from math import isfinite, sqrt
from pathlib import Path


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _unit_vector(values) -> list[float]:
    numbers = [float(value) for value in values]
    if not numbers or not all(isfinite(value) for value in numbers):
        raise ValueError("Invalid embedding vector")
    magnitude = sqrt(sum(value * value for value in numbers))
    return [value / magnitude for value in numbers] if magnitude else [0.0] * len(numbers)


def _fingerprint(passages: list[dict], model_name: str) -> str:
    encoded = json.dumps(
        {
            "model": model_name,
            "passages": [
                [p["passage_id"], p["title"], p["text"]] for p in passages
            ],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


class SemanticRetriever:
    """Cosine similarity over original NASA passages with a pluggable encoder."""

    def __init__(
        self,
        passages: list[dict],
        encoder,
        cache_path: Path | None = None,
        model_name: str = DEFAULT_MODEL,
    ):
        if not passages:
            raise ValueError("Cannot index an empty passage collection")
        self.passages = passages
        self.encoder = encoder
        self.model_name = model_name
        fingerprint = _fingerprint(passages, model_name)
        vectors = None
        if cache_path is not None:
            cache_path = Path(cache_path)
            try:
                with cache_path.open("r", encoding="utf-8") as handle:
                    cached = json.load(handle)
                if cached.get("fingerprint") == fingerprint:
                    vectors = cached.get("vectors")
                    if not isinstance(vectors, list) or len(vectors) != len(passages):
                        vectors = None
            except (OSError, ValueError, TypeError):
                vectors = None

        if vectors is None:
            content = [p["title"] + ". " + p["text"] for p in passages]
            vectors = self.encoder.encode_document(content)
            vectors = [_unit_vector(vector) for vector in vectors]
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
                with temporary.open("w", encoding="utf-8") as handle:
                    json.dump({"fingerprint": fingerprint, "vectors": vectors}, handle)
                temporary.replace(cache_path)
        self.vectors = [_unit_vector(vector) for vector in vectors]
        sizes = {len(v) for v in self.vectors}
        if len(self.vectors) != len(passages) or len(sizes) != 1:
            raise ValueError("Embedding count/dimensions do not match passages")

    @classmethod
    def from_pretrained(
        cls,
        passages: list[dict],
        cache_path: Path | None = None,
        model_name: str = DEFAULT_MODEL,
    ) -> "SemanticRetriever":
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Semantic search requires: pip install -r requirements-app.txt"
            ) from exc
        return cls(
            passages,
            SentenceTransformer(model_name),
            cache_path=cache_path,
            model_name=model_name,
        )

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if not query.strip():
            return []
        query_vector = _unit_vector(self.encoder.encode_query(query))
        if not any(query_vector):
            return []
        ranked = sorted(
            (
                (sum(a * b for a, b in zip(query_vector, vector)), index)
                for index, vector in enumerate(self.vectors)
            ),
            key=lambda item: (-item[0], self.passages[item[1]]["passage_id"]),
        )
        return [
            {"score": score, **self.passages[index]}
            for score, index in ranked[:top_k]
            if score > 0
        ]
