"""Combine BM25 and semantic search results with reciprocal rank fusion."""

from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(
    lexical_hits: list[dict],
    semantic_hits: list[dict],
    top_k: int = 5,
    rank_constant: int = 60,
    max_per_document: int = 2,
) -> list[dict]:
    """Combine ranks, deduplicate passage IDs and diversify source documents."""
    if top_k < 1 or rank_constant < 1 or max_per_document < 1:
        raise ValueError("Invalid hybrid retrieval parameters")

    combined: dict[str, dict] = {}
    rrf_scores: dict[str, float] = defaultdict(float)

    for method, hits in (("bm25", lexical_hits), ("semantic", semantic_hits)):
        seen: set[str] = set()
        for rank, hit in enumerate(hits, start=1):
            passage_id = hit["passage_id"]
            if passage_id in seen:
                continue
            seen.add(passage_id)
            if passage_id not in combined:
                combined[passage_id] = {key: value for key, value in hit.items() if key != "score"}
                combined[passage_id]["methods"] = []
            combined[passage_id]["methods"].append(method)
            rrf_scores[passage_id] += 1.0 / (rank_constant + rank)

    candidates = sorted(
        combined,
        key=lambda passage_id: (-rrf_scores[passage_id], passage_id),
    )
    results: list[dict] = []
    counts: dict[str, int] = defaultdict(int)
    for passage_id in candidates:
        hit = combined[passage_id]
        if counts[hit["file"]] >= max_per_document:
            continue
        counts[hit["file"]] += 1
        results.append({"score": rrf_scores[passage_id], **hit})
        if len(results) == top_k:
            break
    return results


class HybridRetriever:
    def __init__(self, bm25, semantic, candidate_k: int = 30):
        if candidate_k < 1:
            raise ValueError("candidate_k must be positive")
        self.bm25 = bm25
        self.semantic = semantic
        self.candidate_k = candidate_k

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        candidates = max(top_k, self.candidate_k)
        return reciprocal_rank_fusion(
            self.bm25.search(query, top_k=candidates),
            self.semantic.search(query, top_k=candidates),
            top_k=top_k,
        )
