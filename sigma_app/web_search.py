from __future__ import annotations

import os
import time
from urllib.parse import urlparse

import requests

_ENDPOINT = "https://api.tavily.com/search"
_CACHE: dict[str, tuple[float, dict]] = {}
_CACHE_TTL = 300
_MAX_QUERY = 500
_MAX_SNIPPET = 1800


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


def search_web(query: str, max_results: int = 5) -> dict:
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Web Search is not configured. Add TAVILY_API_KEY to the Sigma-AI Render environment.")
    clean_query = " ".join((query or "").split())[:_MAX_QUERY]
    if not clean_query:
        raise ValueError("A search query is required.")
    cache_key = clean_query.casefold()
    now = time.monotonic()
    cached = _CACHE.get(cache_key)
    if cached and now - cached[0] < _CACHE_TTL:
        return cached[1]

    response = requests.post(
        _ENDPOINT,
        headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
        json={
            "query": clean_query,
            "search_depth": "basic",
            "topic": "general",
            "max_results": max(1, min(int(max_results), 5)),
            "include_answer": False,
            "include_raw_content": False,
        },
        timeout=(5, 25),
    )
    if response.status_code == 401:
        raise RuntimeError("Web Search API rejected TAVILY_API_KEY. Check the key in Render.")
    if response.status_code == 429:
        raise RuntimeError("Web Search rate limit reached. Try again later.")
    response.raise_for_status()
    payload = response.json()
    results = []
    for item in payload.get("results", [])[:5]:
        url = str(item.get("url", "")).strip()
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            continue
        results.append({
            "title": str(item.get("title", "Source"))[:240],
            "url": url[:1500],
            "content": str(item.get("content", ""))[:_MAX_SNIPPET],
            "published_date": str(item.get("published_date", ""))[:40],
        })
    result = {"query": clean_query, "results": results}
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
