"""
Central registry binding tool-use schemas to their Python implementations.
This is what gets passed as `tools=[...]` in the API call, and what agent/router.py
uses to dispatch tool_use blocks.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import chromadb_search, tavily_search, semantic_scholar, email_tool

ALL_TOOLS = [
    chromadb_search.TOOL_SCHEMA,
    chromadb_search.DETAIL_TOOL_SCHEMA,
    tavily_search.TOOL_SCHEMA,
    semantic_scholar.TOOL_SCHEMA,
    email_tool.TOOL_SCHEMA,
]

_DISPATCH = {
    "chromadb_search": lambda **kw: chromadb_search.run(**kw),
    "faculty_detail_lookup": lambda **kw: chromadb_search.run_detail_lookup(**kw),
    "tavily_web_search": lambda **kw: tavily_search.run(**kw),
    "semantic_scholar_search": lambda **kw: semantic_scholar.run(**kw),
    "send_summary_email": lambda **kw: email_tool.run(**kw),
}

# Tools that perform an external, potentially irreversible action and therefore
# require the agent to have already confirmed with the user before calling.
CONFIRMATION_REQUIRED_TOOLS = {"send_summary_email"}


def dispatch(tool_name: str, tool_input: dict) -> dict:
    if tool_name not in _DISPATCH:
        return {"error": f"Unknown tool '{tool_name}'."}
    try:
        return _DISPATCH[tool_name](**tool_input)
    except TypeError as e:
        return {"error": f"Bad arguments for '{tool_name}': {e}"}
    except Exception as e:
        return {"error": f"Tool '{tool_name}' raised an exception: {e}"}
