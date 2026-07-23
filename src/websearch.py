"""
websearch.py - Web search augmentation for the Document Q&A Bot.

Opt-in supplement to the local document corpus: when enabled, searches the web
(DuckDuckGo, no API key needed) and scrapes the actual page text for each result,
falling back to the search snippet if a page can't be fetched (blocked, timeout,
non-HTML, etc). Every function here is fail-safe - it returns an empty result
instead of raising, so a flaky network or a blocked site degrades the answer
instead of crashing the app.

This is a genuinely different mode from the rest of the pipeline: retrieval,
embeddings, and (with Ollama) generation all work fully offline, but this module
always needs internet by definition. It's opt-in for exactly that reason.
"""

import logging
import os
import re
from typing import Dict, List

import requests

log = logging.getLogger("websearch")

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 DocumentQABot/1.0"
FETCH_TIMEOUT = int(os.getenv("WEB_SEARCH_TIMEOUT", "6"))
MAX_PAGE_CHARS = int(os.getenv("WEB_SEARCH_MAX_PAGE_CHARS", "1500"))
DEFAULT_MAX_RESULTS = int(os.getenv("WEB_SEARCH_MAX_RESULTS", "3"))


def search_web(query: str, max_results: int = DEFAULT_MAX_RESULTS) -> List[Dict[str, str]]:
    """Returns [{title, url, snippet}, ...] from DuckDuckGo. Never raises - returns
    an empty list on any failure (no internet, ddgs not installed, rate limited)."""
    try:
        from ddgs import DDGS
    except ImportError:
        log.warning("ddgs not installed - web search unavailable (`pip install ddgs`).")
        return []

    try:
        with DDGS() as ddgs:
            raw = ddgs.text(query, max_results=max_results)
        return [
            {"title": r.get("title", "").strip(), "url": r.get("href", ""), "snippet": r.get("body", "").strip()}
            for r in raw
            if r.get("href")
        ]
    except Exception as e:
        log.warning(f"Web search failed: {e}")
        return []


def _strip_html(html: str) -> str:
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer", "noscript", "aside"]):
            tag.decompose()
        text = soup.get_text(separator=" ")
    except ImportError:
        text = re.sub(r"<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", text).strip()


def fetch_page_text(url: str, max_chars: int = MAX_PAGE_CHARS) -> str:
    """Best-effort scrape of a page's visible text. Returns '' on any failure
    (blocked, timeout, non-HTML content, etc) rather than raising."""
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=FETCH_TIMEOUT)
        resp.raise_for_status()
        if "html" not in resp.headers.get("Content-Type", ""):
            return ""
        return _strip_html(resp.text)[:max_chars]
    except Exception as e:
        log.debug(f"Could not fetch {url}: {e}")
        return ""


def gather_web_context(query: str, max_results: int = DEFAULT_MAX_RESULTS) -> List[Dict[str, str]]:
    """
    Searches the web and scrapes each result's page text, falling back to the
    search snippet if the page itself can't be fetched. Returns
    [{title, url, text}, ...] - only entries with usable text are included.
    """
    results = search_web(query, max_results=max_results)
    enriched = []
    for r in results:
        text = fetch_page_text(r["url"])
        if not text:
            text = r.get("snippet", "")
        if text:
            enriched.append({"title": r["title"] or r["url"], "url": r["url"], "text": text})
    return enriched