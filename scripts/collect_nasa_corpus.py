#!/usr/bin/env python3
"""Collect NASA Science text pages for a source-grounded NLP corpus.

No invented data. Original excerpts stay in UTF-8 text; metadata links every saved file
back to its source. Requires network access and respects NASA's robots.txt and pacing.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import urljoin, urlparse, urlunparse
from urllib.robotparser import RobotFileParser
from xml.etree import ElementTree as ET

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = "https://science.nasa.gov"
SITEMAP = BASE + "/wp-sitemap.xml"
ARCHIVE = BASE + "/science-missions/?content_list=true"
USER_AGENT = "StudentNLP-NASAMissionExplorer/1.0 (educational, respectful crawler)"
CATEGORY_QUOTAS = {
    "missions": 60,
    "destinations": 30,
    "discoveries": 25,
    "spacecraft": 20,
    "education": 15,
}
SKIP_PATH_PARTS = (
    "/wp-content/", "/wp-json/", "/feed/", "/search/", "/author/",
    "/tag/", "/category/", "/event/", "/events/", "/video/",
    "/photojournal/", "/multimedia/", "/image/", "/gallery/",
)
SKIP_TITLE = re.compile(r"\b(?:sitemap|cookie policy|privacy policy|contact us)\b", re.I)
RIGHTS_FLAG = re.compile(r"(?:copyright\s*(?:©|\(c\)|\d{4})|©\s*\d{4}|all rights reserved)", re.I)


def canonical_url(url: str) -> str | None:
    """Limit to text pages hosted at science.nasa.gov (no URL query/fragment)."""
    p = urlparse(urljoin(BASE, url))
    if p.scheme != "https" or p.hostname != "science.nasa.gov":
        return None
    path = re.sub("/{2,}", "/", p.path or "/")
    if path == "/" or any(part in path.lower() for part in SKIP_PATH_PARTS):
        return None
    if re.search(r"\.(?:jpg|png|pdf|zip|svg|mp4|xml|webp|gif|txt)$", path, flags=re.I):
        return None
    path = path.rstrip("/") + "/"
    return urlunparse(("https", "science.nasa.gov", path, "", "", ""))


def category_for(url: str) -> str | None:
    p = urlparse(url).path.lower()
    # Order matters: classify mission subpages before mission landing pages.
    if re.search(r"/(?:instrument|instruments|spacecraft|technology|hardware|payload)/", p):
        return "spacecraft"
    if re.search(r"/(?:learn|education|resources|faq|facts|what-is)/", p):
        return "education"
    if re.fullmatch(r"/mission/[^/]+/", p):
        return "missions"
    if re.search(r"/(?:planet|planets|moon|moons|dwarf-planets|asteroids|comets|solar-system|exoplanets|galaxies)/", p):
        # Mission pages can mention a planetary topic in their path.
        return "destinations"
    if re.search(r"/(?:stories|science-news|news|discovery|discoveries|blogs)/", p):
        return "discoveries"
    return None


def get_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=1.2,
                  status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=frozenset(["GET"]),
                  respect_retry_after_header=True)
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "en"})
    return session


class PoliteClient:
    def __init__(self, delay: float):
        self.session = get_session()
        self.delay = delay
        self.previous = 0.0
        self.robots = RobotFileParser()
        self.robots.set_url(BASE + "/robots.txt")
        self.robots.read()   # No requests if user agent is explicitly disallowed.

    def get(self, url: str) -> requests.Response:
        if not self.robots.can_fetch(USER_AGENT, url):
            raise PermissionError(f"Disallowed by NASA robots.txt: {url}")
        gap = self.delay - (time.monotonic() - self.previous)
        if gap > 0:
            time.sleep(gap)
        try:
            response = self.session.get(url, timeout=35)
            response.raise_for_status()
            return response
        finally:
            self.previous = time.monotonic()


def parse_xml_locs(xml: bytes) -> tuple[str, list[str]]:
    root = ET.fromstring(xml)
    tag = root.tag.split("}")[-1]
    locs = []
    for element in root.iter():
        if element.tag.split("}")[-1] == "loc" and element.text:
            locs.append(element.text.strip())
    return tag, locs


def archive_links(client: PoliteClient) -> list[str]:
    """Collect candidate mission links from NASA's actual mission directory."""
    try:
        page = BeautifulSoup(client.get(ARCHIVE).text, "html.parser")
    except requests.RequestException as exc:
        print(f"Mission directory could not be read: {exc}", file=sys.stderr)
        return []
    found = set()
    for a in page.select('a[href*="/mission/"]'):
        url = canonical_url(a.get("href", ""))
        if url and category_for(url) == "missions":
            found.add(url)
    return sorted(found)


def sitemap_links(client: PoliteClient, max_sitemaps: int = 90) -> list[str]:
    """Use the published NASA Science sitemap, not guessed article URLs."""
    typ, first = parse_xml_locs(client.get(SITEMAP).content)
    if typ == "urlset":
        return sorted(set(first))
    if typ != "sitemapindex":
        raise ValueError(f"Unexpected sitemap root: {typ}")
    # Prefer dedicated mission/page sitemaps before broader news/post sitemaps.
    def priority(url: str) -> tuple[int, str]:
        name = urlparse(url).path.lower()
        return (0 if "mission" in name else 1 if "page" in name else 2 if "post" in name else 3, name)
    results = set()
    for child in sorted(first, key=priority)[:max_sitemaps]:
        if urlparse(child).hostname != "science.nasa.gov":
            continue
        try:
            kind, urls = parse_xml_locs(client.get(child).content)
            if kind != "urlset":
                continue
            results.update(url for url in urls if canonical_url(url))
        except (requests.RequestException, ET.ParseError, ValueError) as exc:
            print(f"Skipped sitemap {child}: {exc}", file=sys.stderr)
    return sorted(results)


def extract_article(html: str) -> tuple[str, str, str | None]:
    soup = BeautifulSoup(html, "html.parser")
    for item in soup.select("script, style, nav, header, footer, form, aside, .breadcrumbs, "
                            ".site-header, .site-footer, .navigation, .social-share, "
                            ".related-content, .related-posts, .pagination, .cookie-banner"):
        item.decompose()
    main = (soup.select_one("article .entry-content") or
            soup.select_one("article .content") or
            soup.select_one("main .entry-content") or
            soup.select_one("main article") or
            soup.select_one("main") or
            soup.select_one("article"))
    if main is None:
        return "", "", None
    heading = soup.find("h1") or main.find("h1")
    title = heading.get_text(" ", strip=True) if heading else ""
    if not title:
        og = soup.select_one('meta[property="og:title"]')
        title = og.get("content", "").strip() if og else ""
    if not title and soup.title:
        title = soup.title.get_text(" ", strip=True)
    segments = []
    seen = set()
    # Keep readable paragraphs and explanatory bullet points, not web UI text.
    for tag in main.find_all(["p", "h2", "h3", "li"]):
        if tag.find_parent(["table", "figure", "nav", "aside", "form", "footer", "header"]):
            continue
        if tag.name == "li" and tag.find_parent("li"):
            continue
        s = tag.get_text(" ", strip=True)
        s = re.sub(r"\s+", " ", s)
        if len(s.split()) < (5 if tag.name in ("h2", "h3") else 8):
            continue
        if s in seen:
            continue
        seen.add(s)
        segments.append(s)
    raw_text = "\n\n".join(segments).strip()
    date_tag = soup.select_one('meta[property="article:published_time"], time[datetime]')
    published = (date_tag.get("content") or date_tag.get("datetime")) if date_tag else None
    return title, raw_text, published


def slug_name(url: str) -> str:
    path = urlparse(url).path.strip("/").replace("/", "_")
    stem = re.sub(r"[^a-z0-9]+", "_", path.lower()).strip("_")
    return stem[:100] + "_" + sha256(url.encode()).hexdigest()[:9] + ".txt"


def norm_hash(text: str) -> str:
    return sha256(re.sub(r"\s+", " ", text).strip().lower().encode("utf-8")).hexdigest()


def save_metadata(path: Path, rows: list[dict]) -> None:
    keys = ["file", "category", "title", "source_url", "source_domain",
            "published_date", "collected_at_utc", "word_count", "character_count",
            "sha256", "normalized_sha256", "rights_review_required"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows([{k: row.get(k, "") for k in keys} for row in rows])


def collect(outdir: Path, target: int, delay: float, min_words: int,
            max_candidates: int, max_sitemaps: int) -> int:
    if target < 1:
        raise ValueError("Target must be positive")
    client = PoliteClient(delay)
    meta_path = outdir / "data" / "corpus_metadata.csv"
    existing: list[dict] = []
    if meta_path.exists():
        with meta_path.open(encoding="utf-8", newline="") as fh:
            existing = list(csv.DictReader(fh))
    rows = [r for r in existing if (outdir / r["file"]).exists()]
    urls_saved = {r["source_url"] for r in rows}
    hashes_saved = {r["normalized_sha256"] for r in rows}
    counts = {c: sum(r["category"] == c for r in rows) for c in CATEGORY_QUOTAS}

    mission_urls = archive_links(client)
    sitemap_urls = sitemap_links(client, max_sitemaps=max_sitemaps)
    by_category = {cat: [] for cat in CATEGORY_QUOTAS}
    for url in sorted(set(mission_urls + sitemap_urls)):
        url = canonical_url(url)
        category = category_for(url) if url else None
        if category:
            by_category[category].append(url)
    # Prefer coverage over arbitrary top-level sitemap order, while allowing categories
    # with fewer pages to be topped up from other article categories later.
    preferred = []
    for category, quota in CATEGORY_QUOTAS.items():
        desired = round(quota * target / 150)
        preferred.extend(by_category[category][:max(desired * 4, 40)])
    all_urls = list(dict.fromkeys(preferred + sum((by_category[k] for k in CATEGORY_QUOTAS), [])))
    print("Discovered:", {k: len(v) for k, v in by_category.items()})
    print("Already collected:", len(rows), "of", target)
    tried = 0
    attempted = set()
    errors = []
    collected_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    # First try to meet the preferred category mix. If NASA has fewer suitable pages
    # in some classes, use other real NASA pages to reach the document total.
    for phase in ("balanced", "fill"):
        for url in all_urls:
            if len(rows) >= target or tried >= max_candidates:
                break
            if url in urls_saved or url in attempted:
                continue
            cat = category_for(url)
            if cat not in counts:
                continue
            quota = round(CATEGORY_QUOTAS[cat] * target / 150)
            if phase == "balanced" and counts[cat] >= quota:
                continue
            attempted.add(url)
            tried += 1
            try:
                response = client.get(url)
                title, body, published = extract_article(response.text)
                wc = len(body.split())
                if wc < min_words or SKIP_TITLE.search(title):
                    continue
                h = norm_hash(body)
                if h in hashes_saved:
                    continue
                relative = Path("corpus") / cat / slug_name(url)
                destination = outdir / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(body + "\n", encoding="utf-8")
                raw_hash = sha256((body + "\n").encode("utf-8")).hexdigest()
                record = {
                    "file": relative.as_posix(), "category": cat,
                    "title": title, "source_url": url, "source_domain": "science.nasa.gov",
                    "published_date": published or "", "collected_at_utc": collected_at,
                    "word_count": wc, "character_count": len(body) + 1,
                    "sha256": raw_hash, "normalized_sha256": h,
                    "rights_review_required": str(bool(RIGHTS_FLAG.search(body))),
                }
                rows.append(record)
                urls_saved.add(url)
                hashes_saved.add(h)
                counts[cat] += 1
                if len(rows) % 10 == 0 or len(rows) == target:
                    print("Saved", len(rows), "/", target, "documents")
                    save_metadata(meta_path, rows)
            except (requests.RequestException, PermissionError, ValueError) as exc:
                errors.append({"url": url, "error": str(exc)[:200]})
        if len(rows) >= target or tried >= max_candidates:
            break
    save_metadata(meta_path, rows)
    summary = {
        "target": target, "collected": len(rows), "category_counts": counts,
        "total_words": sum(int(r["word_count"]) for r in rows),
        "unique_urls": len(urls_saved), "unique_content_hashes": len(hashes_saved),
        "failed_requests": len(errors), "rights_review_flags": sum(r.get("rights_review_required") == "True" for r in rows),
        "complete": len(rows) >= target,
    }
    data_dir = outdir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "collection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (data_dir / "collection_errors.json").write_text(json.dumps(errors[:200], indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if len(rows) < target:
        print("Collection is NOT complete: review category distribution and errors; do not invent missing documents.", file=sys.stderr)
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description="Collect source-grounded NASA Science corpus")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--target", type=int, default=150)
    parser.add_argument("--min-words", type=int, default=180)
    parser.add_argument("--delay", type=float, default=1.1, help="minimum delay between HTTP requests")
    parser.add_argument("--max-candidates", type=int, default=2500)
    parser.add_argument("--max-sitemaps", type=int, default=90)
    opts = parser.parse_args()
    try:
        return collect(opts.out.resolve(), opts.target, max(0.8, opts.delay), opts.min_words,
                       opts.max_candidates, opts.max_sitemaps)
    except (requests.RequestException, PermissionError, ET.ParseError, ValueError) as exc:
        print(f"NASA connection/discovery failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
