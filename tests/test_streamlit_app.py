"""Headless Streamlit smoke test, with a real offline BM25 corpus query."""

from pathlib import Path
import unittest

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


@unittest.skipUnless(AppTest is not None, "Streamlit UI dependency not installed")
class StreamlitApplicationTests(unittest.TestCase):
    def test_negative_query_abstains_in_chat(self):
        script = Path(__file__).resolve().parents[1] / "app.py"
        at = AppTest.from_file(str(script), default_timeout=30).run()
        at.chat_input[0].set_value("Who won the FIFA World Cup?").run(timeout=30)
        self.assertFalse(at.exception, str(list(at.exception)))
        response = at.session_state["messages"][-1]
        self.assertIn("couldn't find sufficiently relevant", response["content"])
        self.assertFalse(response["sources"])
        self.assertNotIn("These are relevant excerpts", response["content"])

    def test_example_question_button_and_clear_chat(self):
        script = Path(__file__).resolve().parents[1] / "app.py"
        at = AppTest.from_file(str(script), default_timeout=30).run()
        examples = [button for button in at.button if "Which spacecraft explored Ceres?" in button.label]
        self.assertEqual(len(examples), 1)
        examples[0].click().run(timeout=30)
        self.assertFalse(at.exception, str(list(at.exception)))
        self.assertEqual(len(at.session_state["messages"]), 2)
        clear = [button for button in at.button if button.label == "Clear conversation"]
        self.assertEqual(len(clear), 1)
        clear[0].click().run(timeout=30)
        self.assertFalse(at.session_state["messages"])

    def test_first_nasa_mission_provides_real_launch_date(self):
        script = Path(__file__).resolve().parents[1] / "app.py"
        at = AppTest.from_file(str(script), default_timeout=30).run()
        at.chat_input[0].set_value("when did nasa do its first mission").run(timeout=30)
        self.assertFalse(at.exception, str(list(at.exception)))
        reply = at.session_state["messages"][-1]
        self.assertIn("Pioneer 1", reply["content"])
        self.assertIn("October 11, 1958", reply["content"])
        self.assertEqual(
            reply["sources"][0]["source_url"],
            "https://science.nasa.gov/mission/pioneer-1-able-2/",
        )

    def test_first_research_question_gives_history_not_1991(self):
        script = Path(__file__).resolve().parents[1] / "app.py"
        at = AppTest.from_file(str(script), default_timeout=30).run()
        at.chat_input[0].set_value("when did nasa do its first research").run(timeout=30)
        self.assertFalse(at.exception, str(list(at.exception)))
        reply = at.session_state["messages"][-1]
        self.assertIn("October 1, 1958", reply["content"])
        self.assertIn("do not identify one specific", reply["content"])
        self.assertNotIn("September 1991", reply["content"])
        self.assertEqual(
            reply["sources"][0]["source_url"],
            "https://www.nasa.gov/history/65-years-ago-nasa-begins-operations/",
        )

    def test_first_research_followup_does_not_restart_keyword_search(self):
        script = Path(__file__).resolve().parents[1] / "app.py"
        at = AppTest.from_file(str(script), default_timeout=30).run()
        at.chat_input[0].set_value("when did nasa do its first research").run(timeout=30)
        at.chat_input[0].set_value("is this the first research?").run(timeout=30)
        self.assertFalse(at.exception, str(list(at.exception)))
        reply = at.session_state["messages"][-1]
        self.assertIn("previous source", reply["content"])
        self.assertIn("1958", reply["content"])
        self.assertNotIn("ATLAS series", reply["content"])

    def test_atlas_uars_followup_corrects_historical_mistake(self):
        script = Path(__file__).resolve().parents[1] / "app.py"
        at = AppTest.from_file(str(script), default_timeout=30).run()
        at.session_state["messages"] = [
            {"role": "user", "content": "when did nasa do its first research"},
            {
                "role": "assistant",
                "content": "According to NASA: UARS launched in September 1991.",
                "sources": [{
                    "reference": 1,
                    "passage_id": "atlas:p0001",
                    "title": "ATLAS",
                    "source_url": "https://science.nasa.gov/mission/atlas/",
                    "text": "NASA's Upper Atmosphere Research Satellite (UARS) launched in September 1991.",
                    "excerpt": "UARS launched in September 1991.",
                }],
            },
        ]
        at.run()
        at.chat_input[0].set_value("is this the first research?").run(timeout=30)
        self.assertFalse(at.exception, str(list(at.exception)))
        reply = at.session_state["messages"][-1]
        self.assertTrue(reply["content"].startswith("No."))
        self.assertIn("1991", reply["content"])
        self.assertIn("1958", reply["content"])
        self.assertEqual(len(reply["sources"]), 2)

    def test_second_nasa_research_does_not_claim_new_horizons_date(self):
        script = Path(__file__).resolve().parents[1] / "app.py"
        at = AppTest.from_file(str(script), default_timeout=30).run()
        at.chat_input[0].set_value("when is the second research by nasa made").run(timeout=30)
        self.assertFalse(at.exception, str(list(at.exception)))
        reply = at.session_state["messages"][-1]
        self.assertEqual(len(reply["sources"]), 1)
        self.assertIn("do not establish", reply["content"])
        self.assertNotIn("May 26, 2022", reply["content"])
        self.assertIn("second research", reply["content"])

    def test_start_and_search_without_model_key(self):
        script = Path(__file__).resolve().parents[1] / "app.py"
        at = AppTest.from_file(str(script), default_timeout=30).run()
        self.assertEqual(len(at.exception), 0, str(list(at.exception)))
        self.assertTrue(at.chat_input)
        at.chat_input[0].set_value("Which spacecraft explored Ceres?").run(timeout=30)
        self.assertEqual(len(at.exception), 0, str(list(at.exception)))
        messages = at.session_state["messages"]
        self.assertEqual(len(messages), 2)
        self.assertIn("Ceres", messages[-1]["content"])
        self.assertTrue(messages[-1]["sources"])
        self.assertIn("science.nasa.gov", messages[-1]["sources"][0]["source_url"])


if __name__ == "__main__":
    unittest.main()
