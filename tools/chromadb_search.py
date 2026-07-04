"""
Tool: chromadb_search
Searches the vector database of faculty profiles based on semantic similarity
to the query, returning ranked matches with similarity-derived match scores.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db.chroma_setup import get_collection
import config

TOOL_SCHEMA = {
    "name": "chromadb_search",
    "description": (
        "Searches the faculty profile vector database for professors whose research "
        "matches a natural-language query (e.g. a topic, skill, or interest). Returns "
        "the top matching faculty with a 0-100 match score, their research areas, and "
        "a short snippet. Use this whenever a student asks to find faculty on a topic, "
        "or a professor asks who in the department works on something."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The topic, skill, or research interest to search for, e.g. 'natural language processing' or 'intrusion detection'.",
            },
            "top_k": {
                "type": "integer",
                "description": f"Number of matches to return. Defaults to {config.DEFAULT_MATCH_TOP_K}.",
            },
            "exclude_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Faculty source_file ids to exclude from results (used for 'show me another').",
            },
        },
        "required": ["query"],
    },
}


def _distance_to_score(distance: float) -> int:
    """Converts a Chroma L2/cosine distance into a friendlier 0-100 match score.
    This is a heuristic display transform, not a calibrated probability."""
    score = max(0.0, 1.0 - distance) * 100
    return round(min(100, max(0, score)))


def run(query: str, top_k: int = None, exclude_ids=None) -> dict:
    top_k = top_k or config.DEFAULT_MATCH_TOP_K
    exclude_ids = set(exclude_ids or [])

    collection = get_collection()
    # Over-fetch a bit so we can drop excluded ids and still hit top_k
    fetch_n = min(collection.count(), top_k + len(exclude_ids) + 3)
    if fetch_n <= 0:
        return {"results": [], "message": "Faculty database is empty."}

    results = collection.query(query_texts=[query], n_results=fetch_n)

    matches = []
    ids = results.get("ids", [[]])[0]
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    for doc_id, doc, meta, dist in zip(ids, docs, metas, dists):
        if doc_id in exclude_ids:
            continue
        matches.append(
            {
                "id": doc_id,
                "name": meta.get("name", doc_id),
                "research_areas": meta.get("research_areas", ""),
                "contact": meta.get("contact", ""),
                "open_slots": meta.get("open_slots", ""),
                "match_score": _distance_to_score(dist),
                "snippet": doc[:280].strip() + ("..." if len(doc) > 280 else ""),
            }
        )
        if len(matches) >= top_k:
            break

    return {"query": query, "results": matches}


# --- Scoped detail lookup (supports the "Tell me about Dr. X" intent) ---

DETAIL_TOOL_SCHEMA = {
    "name": "faculty_detail_lookup",
    "description": (
        "Looks up the full profile of one specific faculty member by name (fuzzy match "
        "supported), returning their complete bio, current projects, publications, and "
        "open slots. Use this when the user asks for details about a named faculty member."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "The faculty member's name as given by the user, e.g. 'Dr. Rao' or 'Vikram Chowdary'.",
            }
        },
        "required": ["name"],
    },
}


def run_detail_lookup(name: str) -> dict:
    collection = get_collection()
    results = collection.query(query_texts=[name], n_results=1)

    ids = results.get("ids", [[]])[0]
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    if not ids:
        return {"found": False, "message": f"No faculty profile found matching '{name}'."}

    return {
        "found": True,
        "id": ids[0],
        "name": metas[0].get("name", ids[0]),
        "full_profile": docs[0],
        "contact": metas[0].get("contact", ""),
        "open_slots": metas[0].get("open_slots", ""),
    }
