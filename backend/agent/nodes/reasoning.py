"""
nodes/reasoning.py — Reasoning nodes: simple and deep query enrichment.

Key upgrades:
  - Uses unified canonical find_reference_entry() across title, title_english,
    title_japanese, and title_synonyms (base format → earliest year → highest members).
  - Keeps user's explicit core_tags separate from PMI-expanded tags and reference_tags.
  - Emits a friendly, jargon-free user-facing `notice` (never mentions "dataset")
    when a requested reference title isn't found yet.
"""

from backend.agent.state import AgentState
from backend.services.tag_mapper import (
    _SEMANTIC_FALLBACK,
    _clean_tag,
    _SOURCE_TAGS,
    expand_tags,
    find_reference_entry,
)
from backend.utils.helpers import deduplicate


_HINT_TO_TAGS = {
    "character development": ["drama", "slice of life"],
    "slow burn":             ["romance", "drama", "iyashikei"],
    "plot twist":            ["mystery", "psychological", "suspense"],
    "dark themes":           ["psychological", "horror", "gore", "suspense"],
    "found family":          ["drama", "slice of life", "adventure"],
    "redemption arc":        ["drama", "psychological"],
    "coming of age":         ["school", "drama", "slice of life"],
    "time travel":           ["time travel", "sci-fi", "mystery"],
    "reincarnation":         ["reincarnation", "isekai", "fantasy"],
    "survival":              ["survival", "horror", "gore"],
    "strong female lead":    ["action", "adventure", "shoujo"],
    "anti-hero":             ["psychological", "seinen", "drama"],
    "villainess":            ["villainess", "romance", "fantasy", "isekai"],
    "vampire":               ["vampire", "supernatural", "horror"],
    "mahou shoujo":          ["mahou shoujo", "fantasy", "drama"],
    "idol":                  ["idols (female)", "idols (male)", "performing arts", "showbiz"],
    "psychological":         ["psychological", "mystery", "suspense"],
    "slice of life":         ["slice of life", "iyashikei", "comedy"],
    "comedy":                ["comedy", "parody", "gag humor"],
    "romance":               ["romance", "drama", "shoujo"],
    "tragedy":               ["drama", "psychological"],
    "horror":                ["horror", "supernatural", "gore"],
    "mystery":               ["mystery", "detective", "suspense"],
    "suspense":              ["suspense", "mystery", "psychological"],
    "gore":                  ["gore", "horror", "survival"],
    "historical":            ["historical", "samurai", "military"],
    "military":              ["military", "historical", "drama"],
    "school":                ["school", "comedy", "slice of life"],
    "space":                 ["space", "sci-fi", "mecha"],
    "mecha":                 ["mecha", "sci-fi", "military"],
    "supernatural":          ["supernatural", "mystery", "horror"],
    "mythology":             ["mythology", "fantasy", "historical"],
    "samurai":               ["samurai", "historical", "action"],
    "shounen":               ["shounen", "action", "adventure"],
    "shoujo":                ["shoujo", "romance", "drama"],
    "seinen":                ["seinen", "psychological", "drama"],
    "josei":                 ["josei", "romance", "drama"],
    "sports":                ["sports", "team sports", "combat sports"],
    "martial arts":          ["martial arts", "action", "combat sports"],
    "gourmet":               ["gourmet", "slice of life"],
    "medical":               ["medical", "drama"],
    "workplace":             ["workplace", "slice of life", "drama"],
    "strategy game":         ["strategy game", "high stakes game", "psychological"],
    "high stakes game":      ["high stakes game", "strategy game", "psychological"],
    "performing arts":       ["performing arts", "showbiz", "drama"],
    "boys love":             ["boys love", "romance"],
    "girls love":            ["girls love", "romance"],
    "harem":                 ["harem", "romance", "comedy"],
    "ecchi":                 ["ecchi", "comedy", "romance"],
    "award winning":         ["award winning", "drama"],
    "avant garde":           ["avant garde", "psychological"],
    "isekai":                ["isekai", "fantasy", "reincarnation"],
    "mind games":            ["psychological", "strategy game", "suspense"],
}

_INTENT_TO_STRATEGY = {
    "find_similar":   "reference",
    "mood_search":    "semantic",
    "complex_search": "hybrid",
}


def _extract_entry_tags(entry: dict) -> list:
    raw = list(entry.get("tags", []) or []) + list(entry.get("genres", []) or [])
    out = []
    seen = set()
    for t in raw:
        tl = _clean_tag(t)
        if tl and tl not in _SOURCE_TAGS and tl not in seen:
            seen.add(tl)
            out.append(tl)
    return out


def _resolve_core_tags(raw_tags: list) -> list:
    """
    Keep real catalog tags in core_tags; mood words like "cozy" or "dark" aren't
    MAL tags directly, so they stay out of the strict core-tag gate (and get
    mapped into expanded tags instead).
    """
    resolved = []
    seen = set()
    for t in raw_tags:
        tl = _clean_tag(t)
        if not tl:
            continue
        if tl in _SEMANTIC_FALLBACK and tl in {
            "dark", "gritty", "bleak", "sad", "funny", "scary", "emotional",
            "epic", "slow", "cozy", "chill", "relaxing", "comfort", "cute",
            "complex", "feel-good", "violent", "romantic", "futuristic",
            "magical", "wholesome", "melancholy", "uplifting", "depressing",
            "happy", "thriller", "thrilling", "crime", "cooking", "game",
            "robot", "magic",
        }:
            continue
        if tl not in _SOURCE_TAGS and tl not in seen:
            seen.add(tl)
            resolved.append(tl)
    return resolved


def simple_reasoning_node(state: AgentState) -> AgentState:
    current_tags: list      = state.get("tags", [])
    media_type: str         = state.get("type", "anime")
    reference: str          = state.get("reference", "")
    intent: str             = state.get("intent", "genre_search")
    semantic_hints: list    = state.get("semantic_hints", [])
    requested_formats: list = state.get("requested_formats", [])
    query: str              = state.get("query", "")
    reasoning_trace: list   = list(state.get("reasoning_trace", []))

    is_authenticated: bool     = state.get("is_authenticated", False)
    user_preferences: dict     = state.get("user_preferences") or {}
    conversation_context: dict = state.get("conversation_context") or {}

    core_tags = _resolve_core_tags(current_tags)
    expanded = expand_tags(current_tags, media_type=media_type)

    if is_authenticated:
        preferred = user_preferences.get("preferred_genres", [])
        avoided_lower = {g.lower() for g in user_preferences.get("avoided_genres", [])}
        for genre in preferred:
            gl = genre.lower()
            if gl not in {t.lower() for t in expanded}:
                expanded.append(gl)
        expanded = [t for t in expanded if t.lower() not in avoided_lower]
        core_tags = [t for t in core_tags if t.lower() not in avoided_lower]
        reasoning_trace.append(
            f"[simple_reasoning_node] Applied personalization: "
            f"+{len(preferred)} preferred, filtered {len(avoided_lower)} avoided."
        )

    deduped_tags = deduplicate(expanded)
    search_strategy = "tag_only" if core_tags else "semantic"

    model_input = {
        "query":                query,
        "tags":                 deduped_tags,
        "core_tags":            core_tags,
        "reference_tags":       [],
        "type":                 media_type,
        "reference":            reference,
        "requested_formats":    requested_formats,
        "intent":               intent,
        "semantic_hints":       semantic_hints,
        "search_strategy":      search_strategy,
        "reference_synopsis":   "",
        "complexity":           "simple",
        "is_authenticated":     is_authenticated,
        "user_preferences":     user_preferences,
        "conversation_context": conversation_context,
    }

    reasoning_trace.append(
        f"[simple_reasoning_node] Expanded {len(current_tags)} tag(s) to "
        f"{len(deduped_tags)} via PMI (core={core_tags!r}). "
        f"search_strategy={search_strategy!r}."
    )

    state["tags"]            = deduped_tags
    state["core_tags"]       = core_tags
    state["search_strategy"] = search_strategy
    state["model_input"]     = model_input
    state["reasoning_trace"] = reasoning_trace
    return state


def deep_reasoning_node(state: AgentState) -> AgentState:
    current_tags: list      = state.get("tags", [])
    media_type: str         = state.get("type", "anime")
    reference: str          = state.get("reference", "")
    intent: str             = state.get("intent", "genre_search")
    semantic_hints: list    = state.get("semantic_hints", [])
    requested_formats: list = state.get("requested_formats", [])
    query: str              = state.get("query", "")
    reasoning_trace: list   = list(state.get("reasoning_trace", []))

    is_authenticated: bool     = state.get("is_authenticated", False)
    user_preferences: dict     = state.get("user_preferences") or {}
    conversation_context: dict = state.get("conversation_context") or {}

    # ── Step 1: Resolve explicit core tags & PMI expansion ──────────────────
    core_tags = _resolve_core_tags(current_tags)
    expanded = expand_tags(current_tags, media_type=media_type)
    reasoning_trace.append(
        f"[deep_reasoning_node] Step 1: PMI expansion — "
        f"{len(current_tags)} base tag(s) → {len(expanded)} expanded tag(s) "
        f"(core={core_tags!r})."
    )

    # ── Step 2: Translate semantic hints into expanded tags ─────────────────
    hint_tags_added = []
    for hint in semantic_hints:
        hint_lower = hint.lower()
        for phrase, tags in _HINT_TO_TAGS.items():
            if phrase in hint_lower:
                for t in tags:
                    if t not in expanded:
                        expanded.append(t)
                        hint_tags_added.append(t)
    reasoning_trace.append(
        f"[deep_reasoning_node] Step 2: Semantic hints={semantic_hints!r} "
        f"→ added={hint_tags_added!r}."
    )

    # ── Step 3: Personalization ─────────────────────────────────────────────
    personalization_applied = False
    if is_authenticated:
        preferred = user_preferences.get("preferred_genres", [])
        avoided_lower = {g.lower() for g in user_preferences.get("avoided_genres", [])}
        for genre in preferred:
            gl = genre.lower()
            if gl not in {t.lower() for t in expanded}:
                expanded.append(gl)
        expanded = [t for t in expanded if t.lower() not in avoided_lower]
        core_tags = [t for t in core_tags if t.lower() not in avoided_lower]
        personalization_applied = True
        reasoning_trace.append(
            f"[deep_reasoning_node] Step 3: Applied personalization "
            f"(+{len(preferred)} preferred, -{len(avoided_lower)} avoided)."
        )

    # ── Step 4: Canonical reference lookup ──────────────────────────────────
    reference_synopsis = ""
    reference_tags = []
    reference_found = None
    notice = None

    if reference:
        found_entry = find_reference_entry(reference, media_type=media_type)
        if found_entry is not None:
            reference_found = True
            reference_synopsis = found_entry.get("synopsis", "") or ""
            reference_tags = _extract_entry_tags(found_entry)
            reasoning_trace.append(
                f"[deep_reasoning_node] Step 4: Matched {reference!r} → "
                f"{found_entry.get('title')!r} ({found_entry.get('type')}, "
                f"{found_entry.get('start_year')}). "
                f"{len(reference_tags)} clean reference tag(s)."
            )
        else:
            reference_found = False
            if core_tags or expanded:
                notice = (
                    f"We couldn't find \"{reference}\" yet, so here are "
                    f"recommendations based on the tags in your search."
                )
            else:
                notice = (
                    f"We couldn't find \"{reference}\" yet, so here are "
                    f"some popular, highly-rated picks to get you started."
                )
            reasoning_trace.append(
                f"[deep_reasoning_node] Step 4: Title {reference!r} not found — "
                f"falling back to {'tags' if (core_tags or expanded) else 'popular picks'}."
            )

    # ── Step 5: Strategy selection ──────────────────────────────────────────
    if reference and reference_found is False:
        search_strategy = "hybrid" if (core_tags or expanded) else "popular_fallback"
    else:
        search_strategy = _INTENT_TO_STRATEGY.get(intent, "hybrid")

    deduped_tags = deduplicate(expanded)

    model_input = {
        "query":                   query,
        "tags":                    deduped_tags,
        "core_tags":               core_tags,
        "reference_tags":          reference_tags,
        "type":                    media_type,
        "reference":               reference,
        "requested_formats":       requested_formats,
        "intent":                  intent,
        "semantic_hints":          semantic_hints,
        "search_strategy":         search_strategy,
        "reference_synopsis":      reference_synopsis,
        "complexity":              "complex",
        "is_authenticated":        is_authenticated,
        "user_preferences":        user_preferences,
        "conversation_context":    conversation_context,
        "personalization_applied": personalization_applied,
    }

    reasoning_trace.append(
        f"[deep_reasoning_node] Step 5: search_strategy={search_strategy!r} "
        f"(intent={intent!r}, tags={len(deduped_tags)}, core={len(core_tags)})."
    )

    state["tags"]               = deduped_tags
    state["core_tags"]          = core_tags
    state["reference_tags"]     = reference_tags
    state["reference_found"]    = reference_found
    state["notice"]             = notice
    state["search_strategy"]    = search_strategy
    state["reference_synopsis"] = reference_synopsis
    state["model_input"]        = model_input
    state["reasoning_trace"]    = reasoning_trace
    return state
