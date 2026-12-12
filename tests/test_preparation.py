"""Regression tests for safe corpus loading and passage generation."""

from __future__ import annotations

import csv
from hashlib import sha256
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nasa_explorer.corpus import audit_documents, load_documents
from nasa_explorer.preprocessing import build_passages, indexable_text, lexical_tokens, split_passages


class PreparationTests(unittest.TestCase):
    def _repo(self, directory: Path, text: str, file: str = "corpus/missions/mission.txt") -> None:
        path = directory / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        meta = directory / "data" / "corpus_metadata.csv"
        meta.parent.mkdir(parents=True, exist_ok=True)
        with meta.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "file", "category", "title", "source_url", "sha256"
            ])
            writer.writeheader()
            writer.writerow({
                "file": file,
                "category": "missions",
                "title": "Mars mission",
                "source_url": "https://science.nasa.gov/mission/mars/",
                "sha256": sha256(path.read_bytes()).hexdigest(),
            })

    def test_lexical_tokens_keep_nasa_terms_and_negation(self):
        text = "Mars is not Ceres. NASA's JWST studies 3D data for A-Train and X-ray."
        tokens = lexical_tokens(text)
        for term in ("mars", "not", "ceres", "nasa's", "jwst", "3d", "a-train", "x-ray"):
            self.assertIn(term, tokens)
        self.assertNotIn("mar", tokens)

    def test_passages_keep_original_words_and_limit_length(self):
        text = "\n\n".join(
            f"Sentence {index} describes the NASA mission with useful details."
            for index in range(55)
        )
        passages = split_passages(text, max_words=40)
        self.assertGreater(len(passages), 1)
        self.assertTrue(all(len(chunk.split()) <= 40 for chunk in passages))
        self.assertEqual(" ".join(text.split()), " ".join(" ".join(passages).split()))

    def test_load_and_audit_without_modifying_original(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = "NASA studies 3D tissue chips.\n\nDiscover More Topics From NASA\n"
            self._repo(root, original)
            documents = load_documents(root)
            self.assertEqual(len(documents), 1)
            self.assertEqual(documents[0].text, original)
            self.assertEqual(documents[0].category, "missions")
            self.assertEqual(documents[0].source_url, "https://science.nasa.gov/mission/mars/")
            report = audit_documents(documents)
            self.assertEqual(report["document_count"], 1)
            self.assertEqual(report["review_flags"][0]["issue"], "navigation_boilerplate")
            passages = build_passages(documents, max_words=30)
            self.assertTrue(passages[0]["passage_id"].startswith("mission:p"))
            self.assertEqual(passages[0]["source_url"], documents[0].source_url)
            self.assertEqual((root / "corpus/missions/mission.txt").read_text(), original)

    def test_known_footer_is_removed_only_from_derived_passages(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = (
                "The Dawn mission explored Ceres using scientific instruments.\n\n"
                "Discover More Topics From NASA\n\n"
                "Related website navigation links appear here.\n"
            )
            self._repo(root, original)
            documents = load_documents(root)
            chunks = build_passages(documents)
            self.assertEqual(len(chunks), 1)
            self.assertIn("Dawn mission", chunks[0]["text"])
            self.assertNotIn("Discover More Topics", chunks[0]["text"])
            self.assertNotIn("navigation links", chunks[0]["text"])
            self.assertEqual(documents[0].text, original)
            self.assertEqual(
                (root / "corpus/missions/mission.txt").read_text(encoding="utf-8"),
                original,
            )
            self.assertEqual(
                indexable_text("NASA text without a known footer."),
                "NASA text without a known footer.",
            )

    def test_windows_crlf_checkout_preserves_verified_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = (
                "Dawn explored Ceres.\n\n"
                "NASA uses 3D tissue chips to study microgravity.\n"
            )
            self._repo(root, original)
            path = root / "corpus/missions/mission.txt"
            crlf_data = original.encode("utf-8").replace(b"\n", b"\r\n")
            path.write_bytes(crlf_data)

            documents = load_documents(root)
            self.assertEqual(len(documents), 1)
            self.assertEqual(documents[0].text, original)
            self.assertEqual(
                documents[0].sha256,
                sha256(original.encode("utf-8")).hexdigest(),
            )
            # The loader normalizes in memory, never alters source files.
            self.assertEqual(path.read_bytes(), crlf_data)

    def test_windows_crlf_does_not_hide_content_tampering(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._repo(root, "Dawn explored Ceres.\n")
            path = root / "corpus/missions/mission.txt"
            path.write_bytes(b"Dawn did not explore Ceres.\r\n")

            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_documents(root)

    def test_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._repo(root, "Original article")
            (root / "corpus/missions/mission.txt").write_text("Changed article", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_documents(root)

    def test_path_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._repo(root, "Original article", file="corpus/missions/../mission.txt")
            with self.assertRaisesRegex(ValueError, "Invalid corpus path"):
                load_documents(root)

    def test_short_max_words_is_rejected(self):
        with self.assertRaises(ValueError):
            split_passages("NASA text", max_words=10)


if __name__ == "__main__":
    unittest.main()
