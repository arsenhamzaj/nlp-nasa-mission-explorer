"""Offline semantic/hybrid tests; no model download required."""

from pathlib import Path
import json
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nasa_explorer.hybrid import HybridRetriever, reciprocal_rank_fusion
from nasa_explorer.semantic import SemanticRetriever


EXAMPLES = [
    {"passage_id": "saturn:p1", "file": "saturn.txt", "title": "Saturn",
     "text": "The ringed planet has icy rings.", "source_url": "https://science.nasa.gov/saturn/"},
    {"passage_id": "mars:p1", "file": "mars.txt", "title": "Mars",
     "text": "A robotic rover explores the red planet.", "source_url": "https://science.nasa.gov/mars/"},
]


class FakeEncoder:
    def __init__(self):
        self.documents_called = 0

    def encode_document(self, documents):
        self.documents_called += 1
        return [[1.0, 0.0], [0.0, 1.0]]

    def encode_query(self, query):
        return [0.0, 1.0] if "red planet" in query else [1.0, 0.0]


class SemanticTests(unittest.TestCase):
    def test_semantic_search_returns_source_provenance(self):
        search = SemanticRetriever(EXAMPLES, FakeEncoder())
        hits = search.search("red planet", top_k=2)
        self.assertEqual(hits[0]["passage_id"], "mars:p1")
        self.assertEqual(hits[0]["source_url"], EXAMPLES[1]["source_url"])

    def test_cache_reuse_and_invalidation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vectors.json"
            encoder = FakeEncoder()
            first = SemanticRetriever(EXAMPLES, encoder, cache_path=path)
            self.assertEqual(len(first.vectors), 2)
            self.assertEqual(encoder.documents_called, 1)
            second = SemanticRetriever(EXAMPLES, encoder, cache_path=path)
            self.assertEqual(len(second.vectors), 2)
            self.assertEqual(encoder.documents_called, 1)
            changed = [dict(item) for item in EXAMPLES]
            changed[0]["text"] += " Changed."
            SemanticRetriever(changed, encoder, cache_path=path)
            self.assertEqual(encoder.documents_called, 2)

    def test_empty_input_and_invalid_top(self):
        search = SemanticRetriever(EXAMPLES, FakeEncoder())
        self.assertEqual(search.search(""), [])
        with self.assertRaises(ValueError):
            search.search("Mars", top_k=0)
        with self.assertRaises(ValueError):
            SemanticRetriever([], FakeEncoder())

    def test_rrf_deduplicates_and_preserves_origin(self):
        a = {"passage_id": "saturn:p1", "file": "saturn.txt", "title": "Saturn",
             "text": "Rings", "score": 10.0}
        b = {"passage_id": "mars:p1", "file": "mars.txt", "title": "Mars",
             "text": "Rover", "score": 0.8}
        fused = reciprocal_rank_fusion([a, b], [b, a])
        self.assertEqual(len(fused), 2)
        self.assertEqual(set(fused[0]["methods"]), {"bm25", "semantic"})
        self.assertEqual(set(fused[1]["methods"]), {"bm25", "semantic"})
        self.assertNotIn("score", a.get("methods", {}))

    def test_hybrid_calls_both_retrievers(self):
        class StubSearch:
            def __init__(self, hits):
                self.hits = hits

            def search(self, query, top_k):
                return self.hits[:top_k]

        hits = [{**EXAMPLES[0], "score": 1.0}, {**EXAMPLES[1], "score": 0.5}]
        engine = HybridRetriever(StubSearch(hits), StubSearch(list(reversed(hits))))
        self.assertEqual(len(engine.search("planet")), 2)
