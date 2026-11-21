from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from collect_nasa_corpus import canonical_url, category_for, extract_article, norm_hash, parse_xml_locs, slug_name

class CollectorTests(unittest.TestCase):
    def test_urls(self):
        self.assertEqual(canonical_url("https://science.nasa.gov/mission/juno/?x=1#hello"),
                         "https://science.nasa.gov/mission/juno/")
        self.assertIsNone(canonical_url("https://example.com/not-nasa/"))
        self.assertIsNone(canonical_url("https://science.nasa.gov/wp-content/space.jpg"))

    def test_categories(self):
        self.assertEqual(category_for("https://science.nasa.gov/mission/juno/"), "missions")
        self.assertEqual(category_for("https://science.nasa.gov/mission/juno/spacecraft/"), "spacecraft")
        self.assertEqual(category_for("https://science.nasa.gov/solar-system/planets/jupiter/"), "destinations")
        self.assertEqual(category_for("https://science.nasa.gov/stories/nasa-new-discovery/"), "discoveries")
        self.assertEqual(category_for("https://science.nasa.gov/learn/resources/"), "education")

    def test_parse_xml(self):
        xml = b'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>https://science.nasa.gov/mission/juno/</loc></url></urlset>'
        self.assertEqual(parse_xml_locs(xml), ("urlset", ["https://science.nasa.gov/mission/juno/"]))

    def test_extract_text_preserved(self):
        html = '''<html><head><title>Juno - NASA</title></head><body>
        <header>NO HEADER TEXT</header><main><h1>Juno Mission</h1>
        <p>NASA's Juno spacecraft entered orbit around Jupiter in 2016 to investigate
        the planet's atmosphere and magnetic field.</p>
        <nav><p>This is a navigation item and should not be saved in the corpus.</p></nav>
        <p>Its mission design provides a broad perspective of Jupiter's interior, atmosphere,
        and formation history through detailed measurements.</p></main></body></html>'''
        title, text, published = extract_article(html)
        self.assertEqual(title, "Juno Mission")
        self.assertIn("NASA's Juno", text)
        self.assertNotIn("navigation", text)
        self.assertIsNone(published)
        self.assertEqual(len(text.split("\n\n")), 2)

    def test_hash_and_filename(self):
        self.assertEqual(norm_hash("A   B"), norm_hash("a b"))
        self.assertEqual(slug_name("https://science.nasa.gov/mission/juno/"),
                         slug_name("https://science.nasa.gov/mission/juno/"))

if __name__ == "__main__":
    unittest.main()
