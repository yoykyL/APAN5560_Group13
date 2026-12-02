"""Workstream 1: collect campus news articles into the campus spreadsheet.

Collects headline, URL, date and article text from a university news site
(default: Columbia News) for the private campus evaluation set.

  python collect_campus.py --out ../data/campus/campus_articles.csv --max-articles 100

Then review the sheet by hand and run:
  python prepare_eval_sets.py campus --campus-csv ../data/campus/campus_articles.csv --out-dir ../data/eval

Rules this script follows:
  - checks robots.txt and skips anything it disallows
  - waits --delay seconds between requests (default 2)
  - identifies itself with a descriptive User-Agent
The collected articles belong to their publisher: use them only for this
course project and never commit the CSV to GitHub (.gitignore blocks *.csv).
"""
from __future__ import annotations

import argparse
import re
import time
from urllib import robotparser
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

USER_AGENT = "APAN5560-student-project/1.0 (course research; headline evaluation set)"
DEFAULT_START = ["https://news.columbia.edu/"]
# Columbia News article pages look like https://news.columbia.edu/news/<slug>
DEFAULT_PATTERN = r"^https://news\.columbia\.edu/news/[a-z0-9-]+/?$"
MIN_WORDS = 150


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


def load_robots(base_url: str, session: requests.Session) -> robotparser.RobotFileParser:
    """Fetch robots.txt with our own User-Agent (Python's default one is often blocked,
    which robotparser would wrongly read as 'everything disallowed')."""
    url = urljoin(base_url, "/robots.txt")
    rp = robotparser.RobotFileParser()
    r = session.get(url, timeout=30)
    print(f"robots.txt: HTTP {r.status_code}")
    if r.status_code in (401, 403):
        raise SystemExit("The site refused to serve robots.txt to this script, which means it blocks "
                         "automated access. Collect the articles by hand instead (see the guide).")
    if r.status_code >= 400:
        rp.parse([])            # no robots.txt (e.g. 404): nothing is disallowed
        return rp
    lines = r.text.splitlines()
    rp.parse(lines)
    rules = [l for l in lines if l.lower().startswith(("user-agent", "disallow", "allow", "crawl-delay"))]
    print("  rules found:", "; ".join(rules[:12]) + (" ..." if len(rules) > 12 else ""))
    return rp


def extract_links(html: str, page_url: str, pattern: re.Pattern) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        url = urljoin(page_url, a["href"]).split("#")[0].split("?")[0]
        if pattern.match(url) and url not in links:
            links.append(url)
    return links


def _meta(soup, *names):
    for n in names:
        tag = soup.find("meta", attrs={"property": n}) or soup.find("meta", attrs={"name": n})
        if tag and tag.get("content"):
            return tag["content"].strip()
    return ""


def to_iso_date(text: str) -> str:
    """'2026-11-30T12:00:00Z' or 'November 30, 2026' -> '2026-11-30'."""
    from datetime import datetime
    text = (text or "").strip()
    if re.match(r"\d{4}-\d{2}-\d{2}", text):
        return text[:10]
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%B %d %Y", "%d %B %Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return text


def parse_article(html: str) -> dict:
    """Pull title, date and body text from an article page."""
    soup = BeautifulSoup(html, "html.parser")
    h1 = soup.find("h1")
    title = h1.get_text(" ", strip=True) if h1 else _meta(soup, "og:title")
    meta_date = _meta(soup, "article:published_time", "og:published_time", "dc.date", "date")

    # Remove site chrome and sidebars FIRST, so dates and text come from the article itself.
    # Only the site-wide header goes; an <header> inside the article holds its summary and date.
    for junk in soup(["script", "style", "nav", "footer", "aside", "form", "figure"]):
        junk.decompose()
    for site_header in soup.select("body > header, header#header, div.header-wrapper"):
        site_header.decompose()
    container = soup.find("article") or soup.find("main") or soup.body or soup

    date = meta_date
    if not date:
        tag = container.select_one("[class*='field-cu-date'], [class*='date'] time, time, [class*='date']")
        if tag:
            date = tag.get("datetime") or tag.get_text(" ", strip=True)

    # Paragraphs plus section headings (Q&A articles put questions in h2/h3)
    parts = []
    for el in container.find_all(["p", "h2", "h3"]):
        if el.find_parent(["p", "h2", "h3"]):
            continue
        text = el.get_text(" ", strip=True)
        if el.name in ("h2", "h3"):
            if len(text.split()) >= 3:
                parts.append(text)
        elif len(text.split()) >= 5:          # skip captions, bylines, share links
            parts.append(text)
    body = "\n\n".join(parts)
    return {"title": title, "date_published": to_iso_date(date), "article": body}


def save_rows(rows, out_path):
    import os
    out = pd.DataFrame(rows, columns=["id", "publication", "url", "date_published", "title", "article", "notes"])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"\nSaved {len(out)} articles to {out_path}. Review them by hand before use.")


def from_saved_pages(args):
    """Build the campus sheet from .html files saved in a browser; no network access."""
    from pathlib import Path
    files = sorted(Path(args.from_html_dir).glob("*.htm*"))
    if not files:
        raise SystemExit(f"No .html files in {args.from_html_dir}")
    rows = []
    for f in files:
        html = f.read_text(encoding="utf-8", errors="ignore")
        a = parse_article(html)
        soup = BeautifulSoup(html, "html.parser")
        canon = soup.find("link", rel="canonical")
        url = (canon.get("href") if canon else "") or _meta(soup, "og:url")
        n_words = len(a["article"].split())
        if not a["title"] or n_words < MIN_WORDS:
            print(f"  skip {f.name}: too short ({n_words} words)")
            continue
        rows.append({"id": f"campus{len(rows):03d}", "publication": args.publication, "url": url,
                     "date_published": a["date_published"], "title": a["title"],
                     "article": a["article"], "notes": ""})
        print(f"  [{len(rows)}] {a['title']}  ({n_words} words)")
    save_rows(rows, args.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../data/campus/campus_articles.csv")
    ap.add_argument("--start-url", action="append",
                    help="listing page(s) to collect links from; repeatable. Use {page} for page numbers, "
                         "e.g. https://news.columbia.edu/news?page={page}")
    ap.add_argument("--max-listing-pages", type=int, default=10)
    ap.add_argument("--pattern", default=DEFAULT_PATTERN, help="regex an article URL must match")
    ap.add_argument("--max-articles", type=int, default=100)
    ap.add_argument("--delay", type=float, default=2.0)
    ap.add_argument("--publication", default="Columbia News")
    ap.add_argument("--from-html-dir",
                    help="read article pages you saved from your browser (File > Save Page As, "
                         "'Web Page, HTML Only') instead of downloading anything")
    args = ap.parse_args()

    if args.from_html_dir:
        return from_saved_pages(args)

    starts = args.start_url or DEFAULT_START
    pattern = re.compile(args.pattern)
    session = make_session()
    rp = load_robots(starts[0], session)

    def allowed(url):
        ok = rp.can_fetch(USER_AGENT, url)
        if not ok:
            print(f"  robots.txt disallows {url}; skipping")
        return ok

    def get(url):
        time.sleep(args.delay)
        r = session.get(url, timeout=30)
        r.raise_for_status()
        return r.text

    # 1. Collect article links from the listing pages
    links: list[str] = []
    for start in starts:
        pages = [start.format(page=i) for i in range(args.max_listing_pages)] if "{page}" in start else [start]
        for page_url in pages:
            if not allowed(page_url):
                continue
            try:
                new = [u for u in extract_links(get(page_url), page_url, pattern) if u not in links]
            except requests.RequestException as e:
                print(f"  could not open {page_url}: {e}")
                break
            print(f"{page_url}: {len(new)} new article links")
            if not new:
                break               # past the last page
            links.extend(new)
            if len(links) >= args.max_articles * 2:
                break
    if not links:
        raise SystemExit("No article links found. Open a listing page in your browser, copy one article "
                         "URL, and adjust --pattern to match it.")

    # 2. Fetch each article
    rows = []
    for url in links:
        if len(rows) >= args.max_articles:
            break
        if not allowed(url):
            continue
        try:
            a = parse_article(get(url))
        except requests.RequestException as e:
            print(f"  skip {url}: {e}")
            continue
        n_words = len(a["article"].split())
        if not a["title"] or n_words < MIN_WORDS:
            print(f"  skip {url}: too short ({n_words} words)")
            continue
        rows.append({"id": f"campus{len(rows):03d}", "publication": args.publication, "url": url,
                     "date_published": a["date_published"], "title": a["title"],
                     "article": a["article"], "notes": ""})
        print(f"  [{len(rows)}] {a['title']}  ({n_words} words)")

    out = pd.DataFrame(rows, columns=["id", "publication", "url", "date_published", "title", "article", "notes"])
    import os
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"\nSaved {len(out)} articles to {args.out}. Review them by hand before use.")


if __name__ == "__main__":
    main()
