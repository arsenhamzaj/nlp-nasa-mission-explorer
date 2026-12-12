"""Deterministic tests for the optional local answer extraction safety layer."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nasa_explorer.reader import local_extractive_answer


BASE = {
    "passage_id": "hubble:p001",
    "file": "curated:hubble",
    "title": "Hubble Space Telescope",
    "category": "spacecraft",
    "source_url": "https://science.nasa.gov/mission/hubble/",
    "text": "NASA's Hubble Space Telescope launched on April 24, 1990, aboard Space Shuttle Discovery.",
}


def fake(answer: str, score: float = 0.8):
    def reader(**kwargs):
        return {"answer": answer, "score": score}
    return reader


class LocalReaderTests(unittest.TestCase):
    def test_extracts_date_if_question_and_sentence_match(self):
        result = local_extractive_answer(
            "When did Hubble Space Telescope launch?",
            [BASE],
            fake("April 24, 1990"),
        )
        self.assertEqual(result["mode"], "local-extractive-candidate")
        self.assertIn("April 24, 1990", result["answer"])
        self.assertEqual(len(result["sources"]), 1)
        self.assertIn("science.nasa.gov", result["sources"][0]["source_url"])

    def test_does_not_accept_other_nasa_research_dates(self):
        related = [{
            **BASE,
            "title": "Pluto Stories",
            "text": (
                "New Horizons' second extended mission proposal was "
                "approved on May 26, 2022."
            ),
        }]
        result = local_extractive_answer(
            "when is the second research by nasa made",
            related,
            fake("May 26, 2022", 0.98),
        )
        self.assertEqual(result["mode"], "insufficient-evidence")

    def test_no_model_answer_shows_relevant_passages(self):
        result = local_extractive_answer(
            "When did Hubble Space Telescope launch?",
            [BASE],
            fake("", 0.0),
        )
        self.assertEqual(result["mode"], "extractive-answer")
        self.assertIn("April 24, 1990", result["answer"])

    def test_unrelated_span_not_in_source_is_rejected(self):
        result = local_extractive_answer(
            "When did Hubble Space Telescope launch?",
            [BASE],
            fake("May 26, 2022"),
        )
        self.assertEqual(result["mode"], "extractive-answer")
        self.assertNotIn("May 26, 2022", result["answer"])

    def test_low_confidence_returns_original_source(self):
        result = local_extractive_answer(
            "When did Hubble Space Telescope launch?",
            [BASE],
            fake("April 24, 1990", 0.01),
        )
        self.assertEqual(result["mode"], "extractive-answer")

    def test_invalid_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            local_extractive_answer("NASA?", [BASE], fake("text"), min_confidence=1.5)
        with self.assertRaises(ValueError):
            local_extractive_answer("NASA?", [BASE], fake("text"), max_passages=0)


if __name__ == "__main__":
    unittest.main()
