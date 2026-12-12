"""Headless Streamlit smoke test, with a real offline BM25 corpus query."""

from pathlib import Path
import unittest

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


@unittest.skipUnless(AppTest is not None, "Streamlit UI dependency not installed")
class StreamlitApplicationTests(unittest.TestCase):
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
