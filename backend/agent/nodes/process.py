"""
nodes/process.py — Node 1: Parse the raw user query into structured state fields.
"""

from backend.agent.state import AgentState
from backend.services.query_parser import (
    extract_tags,
    detect_type,
    extract_reference,
    extract_requested_formats,
    extract_intent,
    compute_complexity_score,
    extract_semantic_hints,
)


def process_node(state: AgentState) -> AgentState:
    query: str = state.get("query", "")

    if not query or not query.strip():
        raise ValueError("process_node: 'query' is missing or empty in state.")

    tags              = extract_tags(query)
    media_type        = detect_type(query)
    reference         = extract_reference(query)
    requested_formats = extract_requested_formats(query)
    intent            = extract_intent(query)
    complexity_score  = compute_complexity_score(query)
    semantic_hints    = extract_semantic_hints(query)

    state["tags"]              = tags
    state["core_tags"]         = list(tags)
    state["type"]              = media_type
    state["reference"]         = reference
    state["requested_formats"] = requested_formats
    state["intent"]            = intent
    state["complexity_score"]  = complexity_score
    state["semantic_hints"]    = semantic_hints

    return state
