"""Polite same-domain BFS crawler that extracts clean text from web pages."""

from __future__ import annotations

import time
from dataclasses import dataclass
from urllib.parse import urldefrag, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

# Tags whose text is never useful for a knowledge base.
_NOISE_TAGS = ("script", "style", "header", "footer", "nav", "form", "noscript", "iframe", "svg")

# Tags we harvest text from, in document order.
_CONTENT_TAGS = ("h1", "h2", "h3", "h4", "p", "li", "td", "blockquote", "pre")

_SKIP_EXTENSIONS = (
    ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico",
    ".zip", ".tar", ".gz", ".mp4", ".mp3", ".css", ".js", ".xml", ".json",
)

USER_AGENT = "site2bot/0.1 (+https://github.com/site2bot) polite crawler"


@dataclass
class Page:
    """A crawled page: its URL and the clean text blocks found on it."""

    url: str
    title: str
    blocks: list[str]


def _is_crawlable(url: str, root_netloc: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    if parsed.netloc != root_netloc:
        return False
    return not parsed.path.lower().endswith(_SKIP_EXTENSIONS)


def _extract(soup: BeautifulSoup) -> list[str]:
    """Pull readable text blocks out of a parsed page, deduplicated, in order."""
    for tag in soup(_NOISE_TAGS):
        tag.decompose()

    seen: set[str] = set()
    blocks: list[str] = []
    for el in soup.find_all(_CONTENT_TAGS):
        # Skip elements nested inside another content tag (e.g. <p> inside <li>)
        # so the same text isn't harvested twice.
        if el.find_parent(_CONTENT_TAGS):
            continue
        text = el.get_text(" ", strip=True)
        if len(text) < 20 or text in seen:
            continue
        seen.add(text)
        if el.name in ("h1", "h2", "h3", "h4"):
            text = f"## {text}"
        blocks.append(text)
    return blocks


def crawl(
    root_url: str,
    max_pages: int = 30,
    delay: float = 0.5,
    timeout: int = 15,
    on_page: callable | None = None,
) -> list[Page]:
    """BFS-crawl `root_url`, staying on the same domain.

    Args:
        root_url: Where to start.
        max_pages: Hard cap on pages fetched.
        delay: Seconds to sleep between requests (be polite).
        timeout: Per-request timeout in seconds.
        on_page: Optional callback ``fn(url, n_done, n_total)`` for progress display.
    """
    root_netloc = urlparse(root_url).netloc
    queue: list[str] = [root_url]
    visited: set[str] = set()
    pages: list[Page] = []
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    while queue and len(pages) < max_pages:
        url = queue.pop(0)
        url, _ = urldefrag(url)
        if url in visited:
            continue
        visited.add(url)

        try:
            resp = session.get(url, timeout=timeout)
            resp.raise_for_status()
        except requests.RequestException:
            continue
        if "text/html" not in resp.headers.get("Content-Type", ""):
            continue

        soup = BeautifulSoup(resp.text, "html.parser")
        blocks = _extract(soup)
        title = soup.title.get_text(strip=True) if soup.title else url
        if blocks:
            pages.append(Page(url=url, title=title, blocks=blocks))
            if on_page:
                on_page(url, len(pages), max_pages)

        for a in soup.find_all("a", href=True):
            link = urljoin(url, a["href"])
            link, _ = urldefrag(link)
            if link not in visited and _is_crawlable(link, root_netloc):
                queue.append(link)

        if queue and len(pages) < max_pages:
            time.sleep(delay)

    return pages
