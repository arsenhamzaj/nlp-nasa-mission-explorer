"""Tests for BM25 search and transparent retrieval metrics."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nasa_explorer.retrieval import BM25Retriever, evaluate_labeled_queries


PASSAGES = [
    {"passage_id": "juno:p0001", "file": "corpus/missions/juno.txt",
     "title": "Juno", "category": "missions", "source_url": "https://science.nasa.gov/mission/juno/",
     "text": "Juno traveled to Jupiter to study its magnetic field and atmosphere."},
    {"passage_id": "mars:p0001", "file": "corpus/missions/mars.txt",
     "title": "3D Mars Rover", "category": "missions", "source_url": "https://science.nasa.gov/mission/mars/",
     "text": "NASA sent a rover to Mars with 3D images and cameras."},
    {"passage_id": "ceres:p0001", "file": "corpus/destinations/ceres.txt",
     "title": "Ceres", "category": "destinations", "source_url": "https://science.nasa.gov/solar-system/dwarf-planets/ceres/",
     "text": "Dawn studied dwarf planet Ceres. This is not the planet Mars."},
]


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.retriever = BM25Retriever(PASSAGES)

    def test_relevant_jupiter_result_ranks_first(self):
        hits = self.retriever.search("Which spacecraft visited Jupiter Juno?", top_k=2)
        self.assertEqual(hits[0]["passage_id"], "juno:p0001")
        self.assertEqual(hits[0]["source_url"], PASSAGES[0]["source_url"])

    def test_scientific_identifier_is_searchable(self):
        hits = self.retriever.search("3D rover", top_k=1)
        self.assertEqual(hits[0]["passage_id"], "mars:p0001")

    def test_question_words_do_not_outweigh_subject_terms(self):
        relevant = self.retriever.search("When did Juno study Jupiter?", top_k=1)
        self.assertEqual(relevant[0]["passage_id"], "juno:p0001")

    def test_unmatched_query_returns_no_hits(self):
        self.assertEqual(self.retriever.search("unfindablexyz"), [])

    def test_empty_index_and_invalid_top_are_rejected(self):
        with self.assertRaises(ValueError):
            BM25Retriever([])
        with self.assertRaises(ValueError):
            self.retriever.search("Jupiter", top_k=0)

    def test_evaluation_metrics(self):
        cases = [
            {"query": "Juno Jupiter", "relevant_files": ["corpus/missions/juno.txt"]},
            {"query": "unknownzzzx", "relevant_files": ["corpus/missions/mars.txt"]},
        ]
        results = evaluate_labeled_queries(self.retriever, cases, top_k=2)
        self.assertEqual(results["questions"], 2)
        self.assertAlmostEqual(results["recall_at_k"], 0.5)
        self.assertAlmostEqual(results["mrr_at_k"], 0.5)


if __name__ == "__main__":
    unittest.main()
