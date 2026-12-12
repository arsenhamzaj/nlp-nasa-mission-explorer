"""Safe offline follow-up tests with explicit source metadata."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nasa_explorer.conversation import resolve_question


def history(question="Tell me about the Hubble Space Telescope"):
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": "From NASA: Hubble launched in 1990.",
         "sources": [{
             "title": "Hubble Space Telescope — Launch",
             "category": "spacecraft",
             "source_url": "https://science.nasa.gov/mission/hubble/",
             "text": "Hubble was launched April 24, 1990.",
         }]},
    ]


class ConversationTests(unittest.TestCase):
    def test_resolves_launch_pronoun_to_cited_spacecraft(self):
        result = resolve_question("When was it launched?", history())
        self.assertEqual(result.query, "When was Hubble Space Telescope launched?")
        self.assertIn("Hubble", result.note)
        self.assertEqual(result.clarification, "")

    def test_resolves_possessive_pronoun(self):
        result = resolve_question("What is its orbit?", history())
        self.assertEqual(result.query, "What is Hubble Space Telescope's orbit?")

    def test_explicit_nasa_possessive_needs_no_previous_turn(self):
        for question in (
            "when did nasa do its first mission",
            "when did nasa do its first research",
            "when is nasa doing its second research study",
        ):
            self.assertEqual(resolve_question(question, []).query, question)
            self.assertFalse(resolve_question(question, []).clarification)

    def test_missing_context_requests_subject(self):
        result = resolve_question("When was it launched?", [])
        self.assertIn("Please include its name", result.clarification)

    def test_unrelated_previous_sources_do_not_become_spacecraft(self):
        unrelated = history()
        unrelated[1]["sources"][0]["category"] = "destinations"
        result = resolve_question("When was it launched?", unrelated)
        self.assertIn("can't reliably identify", result.clarification)

    def test_explicit_query_is_unchanged(self):
        result = resolve_question("When did Cassini launch?", history())
        self.assertEqual(result.query, "When did Cassini launch?")
        self.assertFalse(result.note)

    def test_ordinal_research_followup_stays_on_topic(self):
        messages = [
            {"role": "user", "content": "when did nasa do its first research"},
            {"role": "assistant", "content": "Research history", "sources": []},
        ]
        result = resolve_question("What about the second one?", messages)
        self.assertIn("second research project", result.query)
        self.assertIn("previous", result.note)


if __name__ == "__main__":
    unittest.main()
