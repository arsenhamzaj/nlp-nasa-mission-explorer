"""Evidence-based handling of 'first' and follow-up queries."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nasa_explorer.curated import load_curated_passages
from nasa_explorer.history import (
    historical_first_research_answer,
    is_referential_followup,
    unresolved_reference_answer,
)


ROOT = Path(__file__).resolve().parents[1]


class HistoricalQuestionTests(unittest.TestCase):
    def setUp(self):
        self.notes = load_curated_passages(ROOT)

    def test_start_year_not_mistaken_for_first_research_project(self):
        result = historical_first_research_answer(
            "when did nasa do its first research",
            self.notes,
        )
        self.assertEqual(result["mode"], "historical-context")
        self.assertIn("October 1, 1958", result["answer"])
        self.assertIn("1915", result["answer"])
        self.assertNotIn("1991", result["answer"])
        self.assertEqual(len(result["sources"]), 1)

    def test_1991_atlas_followup_is_rejected(self):
        previous = [
            {"role": "user", "content": "when did nasa do its first research"},
            {
                "role": "assistant",
                "content": "UARS launched in September 1991.",
                "sources": [{
                    "passage_id": "atlas:p0001",
                    "title": "ATLAS",
                    "text": "NASA's UARS launched in September 1991.",
                    "excerpt": "UARS launched in September 1991.",
                    "source_url": "https://science.nasa.gov/mission/atlas/",
                }],
            },
        ]
        result = historical_first_research_answer(
            "is this the first research?",
            self.notes,
            previous_messages=previous,
        )
        self.assertTrue(result["answer"].startswith("No."))
        self.assertIn("1991", result["answer"])
        self.assertIn("1958", result["answer"])
        self.assertEqual(len(result["sources"]), 2)

    def test_second_research_does_not_reuse_pluto_date(self):
        from nasa_explorer.history import historical_research_order_answer

        result = historical_research_order_answer(
            "when is the second research by nasa made",
            self.notes,
        )
        self.assertEqual(result["mode"], "research-order-unverifiable")
        self.assertIn("second research", result["answer"])
        self.assertNotIn("May 26, 2022", result["answer"])
        self.assertIn("1958", result["answer"])

    def test_unrelated_pronoun_followup_requests_event_name(self):
        self.assertTrue(is_referential_followup("Is this the discovery?"))
        result = unresolved_reference_answer("Is this the discovery?")
        self.assertEqual(result["mode"], "needs-clarification")
        self.assertFalse(result["sources"])


if __name__ == "__main__":
    unittest.main()
