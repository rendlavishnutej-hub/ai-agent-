"""
Tool: tavily_web_search
Searches the live web (via Tavily's search API) for current research trends.
Used primarily in Professor Mode's Trend Analysis and Gap Analysis flows.
"""
import os
import sys

import requests

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

TAVILY_ENDPOINT = "https://api.tavily.com/search"

TOOL_SCHEMA = {
    "name": "tavily_web_search",
    "description": (
        "Searches the live web for current research trends, recent papers, or hot topics "
        "in a given field. Use this in Professor Mode when a professor asks what's trending "
        "in a research area, or as the first step of a gap analysis."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The research trend query, e.g. 'latest trends in NLP 2026' or 'emerging topics in intrusion detection'.",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of web results to return. Defaults to 5.",
            },
        },
        "required": ["query"],
    },
}


def run(query: str, max_results: int = 5) -> dict:
    if not config.TAVILY_API_KEY:
        return {
            "error": "TAVILY_API_KEY is not configured.",
            "message": (
                "Web trend search is unavailable because no Tavily API key was found. "
                "Set TAVILY_API_KEY in your .env file to enable live trend analysis. "
                "Falling back to a static note: consider checking Semantic Scholar directly "
                "for recent high-citation papers on this topic instead."
            ),
        }

    try:
        resp = requests.post(
            TAVILY_ENDPOINT,
            json={
                "api_key": config.TAVILY_API_KEY,
                "query": query,
                "search_depth": "advanced",
                "max_results": max_results,
                "include_answer": True,
            },
            timeout=20,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as e:
        return {"error": str(e), "message": "Tavily web search request failed."}

    results = [
        {
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "content": r.get("content", "")[:500],
        }
        for r in data.get("results", [])
    ]

    return {
        "query": query,
        "answer": data.get("answer", ""),
        "results": results,
    }
