"""Ensure source-reviewed additions are distinguishable and verifiable."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nasa_explorer.curated import load_curated_passages
from nasa_explorer.corpus import load_documents


ROOT = Path(__file__).resolve().parents[1]


class CuratedTests(unittest.TestCase):
    def test_source_reviewed_first_spacecraft_fact(self):
        passages = load_curated_passages(ROOT)
        self.assertEqual(len(passages), 1)
        fact = passages[0]
        self.assertIn("Pioneer 1", fact["title"])
        self.assertIn("October 11, 1958", fact["text"])
        self.assertIn("first spacecraft mission", fact["text"])
        self.assertEqual(
            fact["source_url"],
            "https://science.nasa.gov/mission/pioneer-1-able-2/",
        )
        self.assertTrue(fact["curated"])

    def test_original_corpus_count_unchanged(self):
        self.assertEqual(len(load_documents(ROOT)), 150)

    def test_optional_curated_facts_file(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(load_curated_passages(Path(folder)), [])


if __name__ == "__main__":
    unittest.main()
