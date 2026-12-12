"""Offline evidence and mock generative-answer tests."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nasa_explorer.answering import answer_bearing_hits, build_evidence, evidence_is_plausible, evidence_only_answer, generate_grounded_answer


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

    def test_irrelevant_questions_and_future_years_abstain(self):
        questions = (
            "Who won the FIFA World Cup?",
            "Who won the World Cup?",
            "What is my password?",
            "What happened on Ceres in 2099?",
        )
        for question in questions:
            with self.subTest(question=question):
                self.assertFalse(evidence_is_plausible(question, HITS))
                reply = evidence_only_answer(question, HITS)
                self.assertEqual(reply["mode"], "insufficient-evidence")
                self.assertEqual(reply["sources"], [])

    def test_relevant_questions_are_not_suppressed(self):
        self.assertTrue(evidence_is_plausible("Who explored Ceres in 2015?", HITS))
        self.assertTrue(evidence_is_plausible("Which dwarf planet did NASA explore?", HITS))

    def test_question_starters_are_not_mistaken_for_named_phrases(self):
        self.assertTrue(evidence_is_plausible(
            "Which NASA spacecraft explored Ceres?",
            HITS,
        ))
        self.assertTrue(evidence_is_plausible(
            "What Ceres dwarf planet did NASA explore?",
            HITS,
        ))

    def test_rejects_non_nasa_citations(self):
        invalid = [{**HITS[0], "source_url": "https://example.com/article"}]
        with self.assertRaisesRegex(ValueError, "non-NASA"):
            build_evidence("Ceres", invalid)

    def test_earliest_nasa_research_is_not_proven_by_unrelated_dates(self):
        from nasa_explorer.answering import answer_bearing_hits, is_first_research_query

        unrelated = [{
            **HITS[0],
            "passage_id": "atlas:p0001",
            "title": "ATLAS",
            "text": (
                "NASA's Upper Atmosphere Research Satellite was launched "
                "in September 1991. This was a research mission."
            ),
        }]
        for question in (
            "when did nasa do its first research",
            "When did NASA do its first research?",
            "is this the first research?",
        ):
            with self.subTest(question=question):
                self.assertTrue(is_first_research_query(question))
                self.assertEqual(answer_bearing_hits(question, unrelated), [])
                reply = evidence_only_answer(question, unrelated)
                self.assertEqual(reply["mode"], "insufficient-evidence")

    def test_when_question_rejects_unrelated_dated_passages(self):
        unrelated = [{
            **HITS[0],
            "text": "NASA's Cassini mission was extended in April 2008. "
                    "This was the mission's first extension.",
        }]
        question = "When did NASA do its first mission?"
        self.assertEqual(answer_bearing_hits(question, unrelated), [])
        self.assertEqual(
            evidence_only_answer(question, unrelated)["mode"],
            "insufficient-evidence",
        )

    def test_first_mission_extracts_answer_date_from_source(self):
        fact = [{
            **HITS[0],
            "passage_id": "curated:first-mission",
            "title": "NASA First Mission — Pioneer 1",
            "source_url": "https://science.nasa.gov/mission/pioneer-1-able-2/",
            "text": "NASA's first spacecraft mission was Pioneer 1, launched on October 11, 1958.",
        }]
        for question in (
            "when did nasa do its first mission",
            "When did NASA do its first mission?",
        ):
            with self.subTest(question=question):
                reply = evidence_only_answer(question, fact)
                self.assertEqual(reply["mode"], "extractive-answer")
                self.assertIn("October 11, 1958", reply["answer"])
                self.assertIn("Pioneer 1", reply["answer"])
                self.assertEqual(len(reply["sources"]), 1)

    def test_when_question_does_not_use_other_mission_date(self):
        hits = [
            {
                **HITS[0],
                "text": "The first exoplanet discovered in 1995 was 51 Pegasi b.",
            },
            {
                **HITS[0],
                "text": "NASA approved a mission extension in April 2008.",
                "passage_id": "other:p2",
            },
        ]
        reply = evidence_only_answer("when did nasa do its first mission", hits)
        self.assertEqual(reply["mode"], "insufficient-evidence")

    def test_second_nasa_research_does_not_reuse_extended_mission_date(self):
        unrelated = [{
            **HITS[0],
            "title": "Pluto Stories",
            "source_url": "https://science.nasa.gov/dwarf-planets/pluto/stories/",
            "text": (
                "On May 26, 2022 NASA's New Horizons mission's "
                "second extended mission proposal was approved."
            ),
        }]
        for query in (
            "when is the second research by nasa made",
            "When was NASA's 2nd research project?",
            "What was NASA's third research study?",
        ):
            with self.subTest(query=query):
                from nasa_explorer.answering import research_order
                self.assertIsNotNone(research_order(query))
                self.assertEqual(evidence_only_answer(query, unrelated)["mode"],
                                 "insufficient-evidence")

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

    def test_bad_model_citation_falls_back_to_real_evidence(self):
        class BadClient:
            def __init__(self):
                class Responses:
                    def create(self, **kwargs):
                        class Result:
                            output_text = "An invented fact with a bad citation [999]."
                        return Result()
                self.responses = Responses()
        response = generate_grounded_answer("Who explored Ceres?", HITS, "fake", BadClient())
        self.assertEqual(response["mode"], "evidence-only")
        self.assertIn("did not provide valid", response["answer"])
        self.assertEqual(response["sources"][0]["source_url"], HITS[0]["source_url"])

    def test_uncited_model_text_falls_back_to_evidence(self):
        class UncitedClient:
            def __init__(self):
                class Responses:
                    def create(self, **kwargs):
                        class Result:
                            output_text = "Some uncited model response."
                        return Result()
                self.responses = Responses()
        response = generate_grounded_answer("Who explored Ceres?", HITS, "fake", UncitedClient())
        self.assertEqual(response["mode"], "evidence-only")

    def test_llm_not_called_without_passages(self):
        client = StubClient()
        answer = generate_grounded_answer("Unknown", [], "test-model", client)
        self.assertEqual(answer["mode"], "insufficient-evidence")
        self.assertFalse(hasattr(client.responses, "kwargs"))


if __name__ == "__main__":
    unittest.main()
