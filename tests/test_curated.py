"""Ensure source-reviewed additions are distinguishable and verifiable."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nasa_explorer.curated import load_curated_passages
from nasa_explorer.corpus import load_documents
from nasa_explorer.preprocessing import build_passages
from nasa_explorer.retrieval import BM25Retriever
from nasa_explorer.answering import evidence_only_answer


ROOT = Path(__file__).resolve().parents[1]


class CuratedTests(unittest.TestCase):
    def test_source_reviewed_first_spacecraft_fact(self):
        passages = load_curated_passages(ROOT)
        self.assertEqual(len(passages), 14)
        fact = passages[0]
        self.assertIn("Pioneer 1", fact["title"])
        self.assertIn("October 11, 1958", fact["text"])
        self.assertIn("first spacecraft mission", fact["text"])
        self.assertEqual(
            fact["source_url"],
            "https://science.nasa.gov/mission/pioneer-1-able-2/",
        )
        self.assertTrue(fact["curated"])

    def test_expanded_nasa_topics_have_auditable_sources(self):
        facts = load_curated_passages(ROOT)
        self.assertEqual(len(facts), 14)
        self.assertEqual(len({item["passage_id"] for item in facts}), 14)
        for item in facts:
            with self.subTest(item=item["passage_id"]):
                self.assertTrue(item["source_url"].startswith(
                    ("https://science.nasa.gov/", "https://www.nasa.gov/")
                ))
                self.assertTrue(item["reviewed_on"])
                self.assertGreater(len(item["text"].split()), 12)
        self.assertTrue(any("Artemis I" in item["title"] for item in facts))
        self.assertTrue(any("Voyager 2" in item["title"] for item in facts))
        self.assertTrue(any("Hubble" in item["title"] for item in facts))

    def test_nasa_history_is_separately_cited(self):
        history = next(
            p for p in load_curated_passages(ROOT)
            if p["passage_id"] == "curated:nasa-naca-research-origins"
        )
        self.assertIn("October 1, 1958", history["text"])
        self.assertIn("1915", history["text"])
        self.assertEqual(
            history["source_url"],
            "https://www.nasa.gov/history/65-years-ago-nasa-begins-operations/",
        )

    def test_original_corpus_count_unchanged(self):
        self.assertEqual(len(load_documents(ROOT)), 150)

    def test_first_mission_natural_question_returns_authoritative_date(self):
        passages = build_passages(load_documents(ROOT)) + load_curated_passages(ROOT)
        engine = BM25Retriever(passages)
        for question in (
            "when did nasa do its first mission",
            "When did NASA do its first mission?",
        ):
            with self.subTest(question=question):
                hits = engine.search(question, top_k=15)
                source_ids = [hit["passage_id"] for hit in hits]
                self.assertIn("curated:first-nasa-spacecraft-pioneer-1", source_ids)
                answer = evidence_only_answer(question, hits)
                self.assertEqual(answer["mode"], "extractive-answer")
                self.assertIn("October 11, 1958", answer["answer"])
                self.assertIn("Pioneer 1", answer["answer"])
                self.assertEqual(
                    answer["sources"][0]["source_url"],
                    "https://science.nasa.gov/mission/pioneer-1-able-2/",
                )

    def test_optional_curated_facts_file(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(load_curated_passages(Path(folder)), [])


if __name__ == "__main__":
    unittest.main()
