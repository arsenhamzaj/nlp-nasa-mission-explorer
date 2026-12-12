"""Small, dependency-free BM25 baseline for source-linked NASA passages."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import log

from .preprocessing import lexical_tokens


# These are common question scaffolding words, not mission identifiers.
# Keep 'not', dates, names and scientific terms in the query.
QUERY_FILLER = frozenset({
    "when", "did", "do", "does", "its", "what", "which", "who",
    "where", "why", "how", "is", "are", "was", "were", "a", "an",
    "the", "to", "of", "in", "on", "for", "my", "me", "tell",
    "about", "can", "you", "it",
})


def retrieval_terms(query: str) -> set[str]:
    words = set(lexical_tokens(query))
    important = words - QUERY_FILLER
    return important or words



class BM25Retriever:
    """Rank passages using lexical evidence; does not generate answers."""

    def __init__(self, passages: list[dict], k1: float = 1.5, b: float = 0.75):
        if not passages:
            raise ValueError("Cannot index an empty passage collection")
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Invalid BM25 parameters")
        self.passages = passages
        self.k1 = k1
        self.b = b
        self.terms = []
        self.lengths = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        for index, passage in enumerate(passages):
            tokens = lexical_tokens(passage["text"])
            # Use title words as additional lexical evidence, not replacement text.
            tokens.extend(lexical_tokens(passage["title"]) * 2)
            counts = Counter(tokens)
            self.terms.append(counts)
            self.lengths.append(len(tokens))
            for term, frequency in counts.items():
                self.postings[term].append((index, frequency))

        self.avg_length = sum(self.lengths) / len(self.lengths)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Return positive-score hits with text and original NASA provenance."""
        if top_k < 1:
            raise ValueError("top_k must be positive")
        scores: dict[int, float] = defaultdict(float)
        count = len(self.passages)
        for term in retrieval_terms(query):
            posting_list = self.postings.get(term, [])
            df = len(posting_list)
            if not df:
                continue
            idf = log(1.0 + (count - df + 0.5) / (df + 0.5))
            for index, frequency in posting_list:
                normalizer = self.k1 * (
                    1.0 - self.b + self.b * self.lengths[index] / self.avg_length
                )
                scores[index] += idf * frequency * (self.k1 + 1.0) / (frequency + normalizer)

        ranked = sorted(
            scores.items(),
            key=lambda item: (-item[1], self.passages[item[0]]["passage_id"]),
        )
        return [
            {"score": score, **self.passages[index]}
            for index, score in ranked[:top_k] if score > 0
        ]


def evaluate_labeled_queries(retriever: BM25Retriever, cases: list[dict], top_k: int = 5) -> dict:
    """Compute document-level Recall@k and MRR on explicitly labeled questions.

    Relevance labels are document paths, while retrieval ranks passages.
    This is not answer-quality evaluation or evidence of general chatbot accuracy.
    """
    if not cases:
        raise ValueError("No labeled evaluation questions")
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    for case in cases:
        relevant = set(case["relevant_files"])
        if not relevant:
            raise ValueError("Every test query needs at least one relevant file")
        hits = retriever.search(case["query"], top_k=top_k)
        retrieved_files = [hit["file"] for hit in hits]
        recalls.append(len(relevant.intersection(retrieved_files)) / len(relevant))
        reciprocal_ranks.append(next(
            (1.0 / (i + 1) for i, file in enumerate(retrieved_files) if file in relevant),
            0.0,
        ))
    return {
        "questions": len(cases),
        "top_k": top_k,
        "recall_at_k": sum(recalls) / len(recalls),
        "mrr_at_k": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "warning": "Seed checks only; larger independently labeled evaluation is needed.",
    }
