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
