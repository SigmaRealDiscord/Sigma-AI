from __future__ import annotations

import os
import time
from urllib.parse import urlparse

import requests

_FIRECRAWL_ENDPOINT = "https://api.firecrawl.dev/v2/search"
_TAVILY_ENDPOINT = "https://api.tavily.com/search"
_CACHE: dict[str, tuple[float, dict]] = {}
_CACHE_TTL = 300
_MAX_QUERY = 500
_MAX_SNIPPET = 1600


def should_search(query: str) -> bool:
    """Auto-search only when a user explicitly requests current or source-backed information."""
    text = (query or "").lower()
    triggers = (
        "search the web", "search online", "look it up", "web search",
        "sources", "source links", "cite sources", "on the internet",
        "найди в интернете", "поищи в интернете", "поищи в сети",
        "источники", "ссылки на источники", "со ссылками",
        "актуальн", "последние новости", "последняя версия",
        "сегодня", "сейчас в интернете", "проверь в интернете",
        "найди источник", "найди информацию",
        "дереккөз", "интернеттен ізде", "соңғы жаңалық",
    )
    return any(item in text for item in triggers)


def _clean_result(item: dict) -> dict | None:
    url = str(item.get("url", "")).strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    content = (
        item.get("markdown")
        or item.get("content")
        or item.get("description")
        or item.get("snippet")
        or item.get("text")
        or ""
    )
    if isinstance(content, dict):
        content = content.get("markdown") or content.get("content") or ""
    return {
        "title": str(item.get("title") or metadata.get("title") or "Source")[:240],
        "url": url[:1500],
        "content": str(content)[:_MAX_SNIPPET],
        "published_date": str(item.get("publishedDate") or item.get("published_date") or metadata.get("publishedTime") or "")[:40],
    }


def _firecrawl_search(query: str, max_results: int) -> dict:
    api_key = os.getenv("FIRECRAWL_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("FIRECRAWL_API_KEY is not configured.")
    response = requests.post(
        _FIRECRAWL_ENDPOINT,
        headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
        json={
            "query": query,
            "limit": max(1, min(int(max_results), 20)),
            "scrapeOptions": {"formats": [{"type": "markdown"}]},
        },
        timeout=(8, 60),
    )
    if response.status_code == 401:
        raise RuntimeError("Firecrawl rejected FIRECRAWL_API_KEY. Check the key in Render.")
    if response.status_code == 402:
        raise RuntimeError("Firecrawl usage or credit limit reached. Check the Firecrawl plan.")
    if response.status_code == 429:
        raise RuntimeError("Firecrawl rate limit reached. Try again later.")
    response.raise_for_status()
    payload = response.json()
    if payload.get("success") is False:
        raise RuntimeError("Firecrawl search failed: " + str(payload.get("error") or "Unknown API error")[:300])
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    raw_results = data.get("web") or payload.get("web") or payload.get("results") or []
    results = []
    for item in raw_results[:max(1, min(int(max_results), 20))]:
        if isinstance(item, dict):
            cleaned = _clean_result(item)
            if cleaned:
                results.append(cleaned)
    return {"query": query, "provider": "Firecrawl", "results": results}


def _tavily_search(query: str, max_results: int) -> dict:
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Neither Firecrawl nor Tavily is configured. Add FIRECRAWL_API_KEY to the Sigma-AI Render environment.")
    response = requests.post(
        _TAVILY_ENDPOINT,
        headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
        json={
            "query": query,
            "search_depth": "basic",
            "topic": "general",
            "max_results": max(1, min(int(max_results), 20)),
            "include_answer": False,
            "include_raw_content": False,
        },
        timeout=(5, 25),
    )
    if response.status_code == 401:
        raise RuntimeError("Tavily rejected TAVILY_API_KEY. Check the key in Render.")
    if response.status_code == 429:
        raise RuntimeError("Tavily rate limit reached. Try again later.")
    response.raise_for_status()
    payload = response.json()
    results = []
    for item in payload.get("results", [])[:max(1, min(int(max_results), 20))]:
        cleaned = _clean_result(item)
        if cleaned:
            results.append(cleaned)
    return {"query": query, "provider": "Tavily", "results": results}


def search_web(query: str, max_results: int = 10) -> dict:
    clean_query = " ".join((query or "").split())[:_MAX_QUERY]
    if not clean_query:
        raise ValueError("A search query is required.")
    cache_key = clean_query.casefold()
    now = time.monotonic()
    cached = _CACHE.get(cache_key)
    if cached and now - cached[0] < _CACHE_TTL:
        return cached[1]

    # Prefer Tavily when configured so the user's Tavily key is actually used.
    # Keep Firecrawl as a fallback for deployments that have not configured Tavily.
    if os.getenv("TAVILY_API_KEY", "").strip():
        result = _tavily_search(clean_query, max_results)
    elif os.getenv("FIRECRAWL_API_KEY", "").strip():
        result = _firecrawl_search(clean_query, max_results)
    else:
        raise RuntimeError("Neither TAVILY_API_KEY nor FIRECRAWL_API_KEY is configured.")

    _CACHE[cache_key] = (now, result)
    if len(_CACHE) > 200:
        for key, value in list(_CACHE.items()):
            if now - value[0] >= _CACHE_TTL:
                _CACHE.pop(key, None)
    return result


def format_search_context(result: dict) -> str:
    rows = []
    for index, item in enumerate(result.get("results", []), start=1):
        rows.append(
            f"[{index}] {item['title']}\nURL: {item['url']}\n"
            + (f"Published: {item['published_date']}\n" if item.get("published_date") else "")
            + f"Content: {item['content']}"
        )
    return "\n\n".join(rows)
