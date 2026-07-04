"""
Tool: semantic_scholar_search
Searches the Semantic Scholar Graph API for live academic papers, with
citation counts, authors, and abstracts. Works without an API key (rate
limited), or with a free key set via SEMANTIC_SCHOLAR_API_KEY for higher limits.
"""
import os
import sys

import requests

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

TOOL_SCHEMA = {
    "name": "semantic_scholar_search",
    "description": (
        "Searches Semantic Scholar for real academic papers matching a query, returning "
        "title, authors, year, abstract, and citation count. Use this to ground trend "
        "analysis or gap analysis in real citation data, or when a student/professor asks "
        "for actual papers on a topic."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The paper search query, e.g. 'retrieval augmented generation hallucination'.",
            },
            "limit": {
                "type": "integer",
                "description": "Max number of papers to return. Defaults to 5, max 20.",
            },
            "year_from": {
                "type": "integer",
                "description": "Optional: only return papers published in or after this year.",
            },
        },
        "required": ["query"],
    },
}


def run(query: str, limit: int = 5, year_from: int = None) -> dict:
    limit = max(1, min(20, limit or 5))
    params = {
        "query": query,
        "limit": limit,
        "fields": "title,authors,year,abstract,citationCount,url,venue",
    }
    if year_from:
        params["year"] = f"{year_from}-"

    headers = {}
    if config.SEMANTIC_SCHOLAR_API_KEY:
        headers["x-api-key"] = config.SEMANTIC_SCHOLAR_API_KEY

    try:
        resp = requests.get(
            f"{config.SEMANTIC_SCHOLAR_BASE_URL}/paper/search",
            params=params,
            headers=headers,
            timeout=20,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as e:
        return {"error": str(e), "message": "Semantic Scholar request failed (it may be rate-limiting; consider adding SEMANTIC_SCHOLAR_API_KEY)."}

    papers = []
    for p in data.get("data", []):
        authors = ", ".join(a.get("name", "") for a in (p.get("authors") or [])[:5])
        papers.append(
            {
                "title": p.get("title", ""),
                "authors": authors,
                "year": p.get("year"),
                "venue": p.get("venue", ""),
                "citation_count": p.get("citationCount", 0),
                "abstract": (p.get("abstract") or "")[:400],
                "url": p.get("url", ""),
            }
        )

    return {"query": query, "papers": papers, "total_found": data.get("total", len(papers))}
