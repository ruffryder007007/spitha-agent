"""Lightweight web search (DuckDuckGo / SearXNG) and clean HTML fetch tools."""

from __future__ import annotations

import os
import re
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from bs4 import BeautifulSoup, Tag

from spitha.tools.spill import SpillStore

_DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (compatible; SpithaAgent/0.1; +https://github.com/spitha-agent)"
)
_DDG_HTML_URL = "https://html.duckduckgo.com/html/"
_STRIP_TAGS = (
    "script",
    "style",
    "noscript",
    "nav",
    "footer",
    "header",
    "aside",
    "svg",
    "iframe",
    "form",
    "button",
)


def _unwrap_ddg_url(href: str) -> str:
    """Extract target URL from DuckDuckGo redirect links like ``/l/?uddg=...``."""
    if not href:
        return ""
    parsed = urlparse(href)
    if parsed.path.startswith("/l/") or "uddg" in parsed.query:
        qs = parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
    if href.startswith("//"):
        return "https:" + href
    return href


def _parse_ddg_html(html: str, max_results: int) -> list[dict[str, str]]:
    soup = BeautifulSoup(html, "html.parser")
    results: list[dict[str, str]] = []

    for node in soup.select(".result"):
        link = node.select_one(".result__a") or node.find("a")
        if link is None:
            continue
        title = " ".join(link.get_text(" ", strip=True).split())
        href = _unwrap_ddg_url(str(link.get("href", "")))
        if not title or not href:
            continue
        snippet_node = node.select_one(".result__snippet")
        snippet = (
            " ".join(snippet_node.get_text(" ", strip=True).split())
            if snippet_node is not None
            else ""
        )
        results.append({"title": title, "url": href, "snippet": snippet})
        if len(results) >= max_results:
            break

    return results


def html_to_text(html: str) -> str:
    """Convert raw HTML into clean, compact readable text/markdown."""
    soup = BeautifulSoup(html, "html.parser")

    title_text = ""
    if soup.title and soup.title.string:
        title_text = " ".join(soup.title.string.split())

    for tag in soup.find_all(_STRIP_TAGS):
        tag.decompose()

    root: Tag | BeautifulSoup = (
        soup.find("main")
        or soup.find("article")
        or soup.body
        or soup
    )

    # If <main>/<article> is almost empty, fall back to <body> or full soup.
    if root is not soup and len(root.get_text(strip=True)) < 40:
        root = soup.body or soup

    blocks: list[str] = []
    if title_text:
        blocks.append(f"# {title_text}")

    heading_levels = {"h1": "#", "h2": "##", "h3": "###", "h4": "####", "h5": "#####", "h6": "######"}

    for elem in root.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "blockquote"]):
        # Skip nested items already captured by an ancestor block.
        if elem.name != "li" and elem.find_parent(["pre", "blockquote"]):
            continue
        if elem.name == "pre":
            code = elem.get_text().strip("\n")
            if code:
                blocks.append(f"```\n{code}\n```")
            continue

        text = " ".join(elem.get_text(" ", strip=True).split())
        if not text:
            continue

        if elem.name in heading_levels:
            # Avoid duplicating the page <title> as an immediate identical H1.
            if elem.name == "h1" and title_text and text.lower() == title_text.lower():
                continue
            blocks.append(f"{heading_levels[elem.name]} {text}")
        elif elem.name == "li":
            blocks.append(f"- {text}")
        elif elem.name == "blockquote":
            blocks.append(f"> {text}")
        else:
            blocks.append(text)

    if len(blocks) <= (1 if title_text else 0):
        raw_text = root.get_text("\n", strip=True)
        lines = [" ".join(line.split()) for line in raw_text.splitlines() if line.strip()]
        if title_text and lines and lines[0].lower() == title_text.lower():
            lines = lines[1:]
        blocks.extend(lines)

    joined = "\n\n".join(blocks)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


async def web_search(
    query: str,
    max_results: int = 5,
    *,
    client: httpx.AsyncClient | None = None,
    searxng_url: str | None = None,
) -> str:
    """Search the web via SearXNG (if ``SPITHA_SEARXNG_URL`` is set) or DuckDuckGo HTML."""
    q = query.strip()
    if not q:
        raise ValueError("query must not be empty")

    limit = max(1, min(int(max_results), 15))
    searx = (searxng_url if searxng_url is not None else os.environ.get("SPITHA_SEARXNG_URL", "")).strip()

    owns_client = client is None
    http = client or httpx.AsyncClient(
        timeout=15.0,
        follow_redirects=True,
        headers={"User-Agent": _DEFAULT_USER_AGENT},
    )

    try:
        results: list[dict[str, str]] = []
        if searx:
            endpoint = f"{searx.rstrip('/')}/search"
            resp = await http.get(endpoint, params={"q": q, "format": "json"})
            resp.raise_for_status()
            payload = resp.json()
            for item in payload.get("results", [])[:limit]:
                title = str(item.get("title", "")).strip()
                url = str(item.get("url", "")).strip()
                snippet = " ".join(str(item.get("content", "")).split())
                if title or url:
                    results.append({"title": title or url, "url": url, "snippet": snippet})
        else:
            resp = await http.post(_DDG_HTML_URL, data={"q": q})
            resp.raise_for_status()
            results = _parse_ddg_html(resp.text, limit)
    except (httpx.HTTPError, OSError, ValueError) as exc:
        return f"Web search unavailable ({type(exc).__name__}: {exc}). Check network connectivity."
    finally:
        if owns_client:
            await http.aclose()

    if not results:
        return f"No web results found for: {q}"

    lines: list[str] = []
    for idx, item in enumerate(results, start=1):
        entry = f"{idx}. {item['title']}\n   {item['url']}"
        if item["snippet"]:
            entry += f"\n   {item['snippet']}"
        lines.append(entry)
    return "\n".join(lines)


async def web_fetch(
    url: str,
    max_chars: int | None = 4000,
    *,
    spill_store: SpillStore | None = None,
    client: httpx.AsyncClient | None = None,
) -> str:
    """Fetch a URL and extract clean readable text/markdown, spilling if oversized."""
    target = url.strip()
    parsed = urlparse(target)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid HTTP(S) URL: {url!r}")

    limit = None if max_chars is None else max(200, int(max_chars))
    owns_client = client is None
    http = client or httpx.AsyncClient(
        timeout=20.0,
        follow_redirects=True,
        headers={"User-Agent": _DEFAULT_USER_AGENT},
    )

    try:
        resp = await http.get(target)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "").lower()
        body = resp.text
    except (httpx.HTTPError, OSError) as exc:
        return f"Failed to fetch {target} ({type(exc).__name__}: {exc})."
    finally:
        if owns_client:
            await http.aclose()

    if "html" in content_type or "<html" in body[:500].lower() or "<body" in body[:500].lower():
        extracted = html_to_text(body)
    else:
        extracted = body.strip()

    if not extracted:
        return f"[{target}: empty content]"

    header = f"[URL: {target}]\n"
    full_text = header + extracted

    if limit is not None and len(full_text) > limit:
        if spill_store is not None:
            return spill_store.maybe_spill(full_text, max_chars=limit).content
        return full_text[:limit] + f"\n... [truncated {len(full_text) - limit} chars]"

    return full_text


__all__ = ["html_to_text", "web_fetch", "web_search"]
