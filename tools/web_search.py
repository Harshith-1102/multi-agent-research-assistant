"""
Web Search Tool — wraps the Tavily API.

WHY THIS FILE EXISTS:
The Search Agent needs to query the web, but it shouldn't have to know
HTTP details, authentication, or how to parse Tavily's raw JSON response.
This file hides all of that behind ONE simple function: tavily_search().

WHY TAVILY (not raw Google/Bing):
Tavily is built specifically for AI agents — it returns clean, pre-extracted
text content instead of raw HTML that we'd have to scrape ourselves.
"""

import os
from typing import List, Dict


def tavily_search(query: str, max_results: int = 5) -> List[Dict]:
    """
    Searches the web using Tavily and returns clean, structured results.

    Args:
        query: the search query string
        max_results: how many results to return (default 5)

    Returns:
        List of dicts: [{"url": str, "title": str, "content": str, "score": float}, ...]
        Returns an empty list if the search fails (caller should handle this gracefully).
    """
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        print("[Search Error] TAVILY_API_KEY not set in environment.")
        return []

    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=api_key)
        response = client.search(
            query=query,
            search_depth="advanced",   # deeper crawl, not just a snippet
            max_results=max_results,
            include_answer=False,      # we generate our own answer downstream
            include_raw_content=False,  # the cleaned 'content' field is enough
        )

        results = []
        for r in response.get("results", []):
            results.append({
                "url": r.get("url", ""),
                "title": r.get("title", "Untitled"),
                "content": r.get("content", ""),
                "score": r.get("score", 0.0),
            })

        return results

    except Exception as e:
        print(f"[Search Error] {e}")
        return []
