"""Offline evidence and mock generative-answer tests."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nasa_explorer.answering import build_evidence, evidence_only_answer, generate_grounded_answer


HITS = [{
    "passage_id": "ceres:p0001",
    "file": "corpus/destinations/ceres.txt",
    "title": "Ceres",
    "text": "Ceres is a dwarf planet in the asteroid belt. NASA's Dawn explored Ceres in 2015.",
    "source_url": "https://science.nasa.gov/dwarf-planets/ceres/",
    "score": 17.0,
}]


class StubResponses:
    def create(self, **kwargs):
        self.kwargs = kwargs

        class Output:
            output_text = "NASA's Dawn explored Ceres in 2015. [1]"
        return Output()


class StubClient:
    def __init__(self):
        self.responses = StubResponses()


class AnsweringTests(unittest.TestCase):
    def test_evidence_mode_keeps_source_text_and_link(self):
        answer = evidence_only_answer("Who explored Ceres?", HITS)
        self.assertEqual(answer["mode"], "evidence-only")
        self.assertIn("NASA's Dawn explored Ceres in 2015.", answer["answer"])
        self.assertEqual(answer["sources"][0]["source_url"], HITS[0]["source_url"])

    def test_no_hits_abstains(self):
        self.assertEqual(
            evidence_only_answer("Something unknown", [])["mode"],
            "insufficient-evidence",
        )

    def test_rejects_non_nasa_citations(self):
        invalid = [{**HITS[0], "source_url": "https://example.com/article"}]
        with self.assertRaisesRegex(ValueError, "non-NASA"):
            build_evidence("Ceres", invalid)

    def test_llm_receives_bounded_untrusted_passages(self):
        client = StubClient()
        answer = generate_grounded_answer("Who explored Ceres?", HITS, "test-model", client)
        self.assertEqual(answer["mode"], "model-generated-unverified")
        self.assertIn("[1]", answer["answer"])
        call = client.responses.kwargs
        self.assertFalse(call["store"])
        self.assertEqual(call["model"], "test-model")
        self.assertIn("NASA PASSAGES", call["input"])
        self.assertIn("ONLY facts", call["instructions"])

    def test_llm_not_called_without_passages(self):
        client = StubClient()
        answer = generate_grounded_answer("Unknown", [], "test-model", client)
        self.assertEqual(answer["mode"], "insufficient-evidence")
        self.assertFalse(hasattr(client.responses, "kwargs"))


if __name__ == "__main__":
    unittest.main()
