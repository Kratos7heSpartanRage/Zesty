"""
services/query_parser.py — Extracts structured features from a raw user query.

Responsibilities:
    - extract_tags(query)              : Pull descriptive mood/genre keywords
    - detect_type(query)               : Identify if the user wants anime or manga
    - extract_reference(query)         : Find a reference title using "like X" pattern
                                         (strips trailing media-type suffixes from UI toggle)
    - extract_requested_formats(query) : Detect explicit format asks (movie, ova, special, etc.)
    - extract_intent(query)            : Classify query purpose (rule-based)
    - compute_complexity_score(query)  : Score query complexity in [0.0, 1.0]
    - extract_semantic_hints(query)    : Find nuanced preference phrases
"""

import re
from typing import List


TAG_KEYWORDS: List[str] = [
    # Action / Adventure
    "action", "adventure", "martial arts", "samurai", "military",
    "survival", "gore", "super power", "combat sports",
    # Drama / Emotion
    "drama", "romance", "slice of life", "iyashikei", "memoir",
    "romantic subtext",
    # Comedy
    "comedy", "parody", "gag humor",
    # Mature / Niche
    "ecchi", "harem", "reverse harem", "boys love", "girls love",
    "mahou shoujo", "magical sex shift",
    # Dark / Thriller
    "horror", "psychological", "suspense", "mystery", "detective",
    "organized crime", "delinquents", "vampire",
    # Fantasy / Sci-Fi
    "fantasy", "sci-fi", "supernatural", "mythology", "isekai",
    "reincarnation", "time travel", "space", "mecha",
    # Demographic
    "shounen", "shoujo", "seinen", "josei", "kids",
    # School / Slice
    "school", "childcare", "adult cast", "crossdressing",
    "otaku culture", "anthropomorphic", "pets",
    # Sports / Games
    "sports", "team sports", "racing", "strategy game",
    "high stakes game", "video game",
    # Arts / Culture
    "historical", "performing arts", "showbiz", "idols (female)",
    "idols (male)", "visual arts", "gourmet", "medical", "educational",
    "workplace",
    # Misc
    "award winning", "avant garde", "love polygon", "villainess", "cgdct",
    # User-typed mood/vibe words (mapped via _SEMANTIC_FALLBACK)
    "dark", "gritty", "bleak", "sad", "funny", "scary", "emotional", "epic",
    "slow", "cozy", "chill", "relaxing", "comfort", "cute", "complex",
    "feel-good", "violent", "romantic", "futuristic", "magical", "wholesome",
    "melancholy", "uplifting", "depressing", "happy", "thriller", "thrilling",
    "crime", "cooking", "game", "robot", "magic",
]

# Trailing filler/media words that often appear after "like <Title>"
_REF_TRAILING_RE = re.compile(
    r"\s+(?:anime|manga|manhwa|manhua|shows?|series|movies?|films?|ova|ovas|"
    r"specials?|recommendations?|recs?|please|plz)\s*$",
    re.IGNORECASE,
)

_FORMAT_PATTERNS = {
    "movie":       r"\b(?:movies?|films?)\b",
    "ova":         r"\bovas?\b",
    "ona":         r"\bonas?\b",
    "special":     r"\bspecials?\b",
    "music":       r"\bmusic\s+videos?\b",
    "one_shot":    r"\bone[\s-]?shots?\b",
    "light_novel": r"\blight\s+novels?\b",
    "novel":       r"\bnovels?\b",
    "doujinshi":   r"\bdoujinshi\b",
    "manhwa":      r"\bmanhwa\b",
    "manhua":      r"\bmanhua\b",
    "tv":          r"\btv\s+(?:series|shows?)\b",
}

_MOOD_WORDS: List[str] = [
    "dark", "gritty", "bleak", "sad", "feel-good", "happy", "melancholy",
    "uplifting", "depressing", "wholesome", "scary", "emotional", "cozy",
    "chill", "relaxing", "comfort", "violent", "romantic", "funny", "cute",
    "epic", "complex",
]

_CHARACTER_PHRASES: List[str] = [
    "strong female lead", "anti-hero", "protagonist",
    "villain", "character development", "villainess",
]

_CONJUNCTIONS: List[str] = ["and", "with", "but not"]

_SEMANTIC_HINT_PHRASES: List[str] = [
    "character development", "plot twist", "slow burn", "coming of age",
    "redemption arc", "found family", "dark themes", "time travel",
    "reincarnation", "isekai", "survival",
    "strong female lead", "anti-hero", "villainess", "vampire",
    "mahou shoujo", "idol",
    "psychological", "slice of life", "comedy", "romance", "tragedy",
    "horror", "mystery", "suspense", "gore",
    "historical", "military", "school", "space", "mecha",
    "supernatural", "mythology", "samurai",
    "shounen", "shoujo", "seinen", "josei",
    "sports", "martial arts", "gourmet", "medical", "workplace",
    "strategy game", "high stakes game", "performing arts",
    "boys love", "girls love", "harem", "ecchi",
    "award winning", "avant garde", "mind games",
]


def extract_tags(query: str) -> List[str]:
    """Scan the query for known mood/genre keywords (lowercase, deduplicated)."""
    query_lower = query.lower()
    found: List[str] = []
    for tag in TAG_KEYWORDS:
        pattern = r"\b" + re.escape(tag) + r"\b"
        if re.search(pattern, query_lower):
            found.append(tag)
    return found


def detect_type(query: str) -> str:
    """Detect whether the user wants anime or manga (defaults to anime)."""
    query_lower = query.lower()
    if re.search(r"\b(?:manga|manhwa|manhua|doujinshi|light\s+novel)\b", query_lower):
        return "manga"
    if re.search(r"\banime\b", query_lower):
        return "anime"
    return "anime"


def extract_requested_formats(query: str) -> List[str]:
    """Detect explicit media format requests (e.g. movie, ova, special, one_shot)."""
    query_lower = query.lower()
    return [
        fmt for fmt, pat in _FORMAT_PATTERNS.items()
        if re.search(pat, query_lower)
    ]


def extract_reference(query: str) -> str:
    """
    Extract a reference title from "like <Title>" / "similar to <Title>".

    Strips trailing media words (e.g. "like Berserk manga" -> "Berserk") so
    frontend toggles that append "anime"/"manga" don't break title lookup.
    """
    match = re.search(r"\b(?:like|similar\s+to)\s+([^,\.?]+)", query, re.IGNORECASE)
    if not match:
        return ""
    ref = match.group(1).strip()
    # Strip trailing filler/media words repeatedly
    prev = None
    while prev != ref:
        prev = ref
        ref = _REF_TRAILING_RE.sub("", ref).strip()
    # Preserve casing for titles like "Steins;Gate" or "Re:Zero" if user typed mixed case
    if ref.islower() or ref.isupper():
        return ref.title()
    return ref


def extract_intent(query: str) -> str:
    """Classify the user's query intent using rule-based heuristics."""
    query_lower = query.lower()
    if re.search(r"\b(?:like|similar\s+to)\s+\S", query_lower):
        return "find_similar"
    for mood in _MOOD_WORDS:
        if re.search(r"\b" + re.escape(mood) + r"\b", query_lower):
            return "mood_search"
    for phrase in _CHARACTER_PHRASES:
        if phrase in query_lower:
            return "character_search"
    tag_matches = sum(
        1 for tag in TAG_KEYWORDS
        if re.search(r"\b" + re.escape(tag) + r"\b", query_lower)
    )
    has_conjunction = any(
        re.search(r"\b" + re.escape(conj) + r"\b", query_lower)
        for conj in _CONJUNCTIONS
    )
    if tag_matches >= 2 and has_conjunction:
        return "complex_search"
    return "genre_search"


def compute_complexity_score(query: str) -> float:
    """Compute a complexity score in [0.0, 1.0]."""
    query_lower = query.lower()
    score = 0.0
    if re.search(r"\b(?:like|similar\s+to)\s+\S", query_lower):
        score += 0.5
    if len(query.split()) > 8:
        score += 0.3
    if extract_semantic_hints(query):
        score += 0.2
    tag_matches = sum(
        1 for tag in TAG_KEYWORDS
        if re.search(r"\b" + re.escape(tag) + r"\b", query_lower)
    )
    has_conjunction = any(
        re.search(r"\b" + re.escape(conj) + r"\b", query_lower)
        for conj in _CONJUNCTIONS
    )
    if tag_matches >= 2 and has_conjunction:
        score += 0.3
    return min(1.0, max(0.0, score))


def extract_semantic_hints(query: str) -> List[str]:
    """Return nuanced preference phrases matched in the query."""
    query_lower = query.lower()
    return [phrase for phrase in _SEMANTIC_HINT_PHRASES if phrase in query_lower]
