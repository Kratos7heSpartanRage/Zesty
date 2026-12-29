"""
services/tag_mapper.py — Dataset-aware tag expansion & canonical reference lookup.

Key improvements:
  1. Uses Pointwise Mutual Information (PMI) with a minimum co-occurrence floor
     instead of raw frequency counts — prevents ultra-common tags like "action"
     or "fantasy" from polluting "slice of life" expansions.
  2. Excludes adaptation-source labels ("manga", "light_novel", "original", etc.)
     and empty strings from the index.
  3. Provides unified canonical reference lookup (exact → prefix/word-boundary →
     substring) across title, title_english, title_japanese, and title_synonyms,
     breaking ties by base format → earliest start_year → highest members so
     "Attack on Titan" always resolves to Season 1 (Shingeki no Kyojin, 2013).
"""

import json
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_BASE_DIR = Path(__file__).resolve().parents[2]
_ANIME_PATH = _BASE_DIR / "data" / "refined_anime_dataset.json"
_MANGA_PATH = _BASE_DIR / "data" / "refined_manga_dataset.json"

_TOP_N_RELATED = 3
_MIN_COOCCUR = 10
_MIN_PMI = 0.35

# Niche/sensitive tags that should never be auto-added unless explicitly requested
_NO_AUTO_EXPAND = {
    "ecchi", "harem", "reverse harem", "boys love", "girls love",
    "magical sex shift", "idols (female)", "idols (male)", "crossdressing",
}

# Adaptation-source labels that must never leak into content tag expansion
_SOURCE_TAGS = {
    "4_koma_manga", "book", "card_game", "game", "light_novel", "manga",
    "mixed_media", "novel", "original", "other", "picture_book", "radio",
    "visual_novel", "web_manga", "web_novel",
}

# Semantic fallback for mood/vibe words users type that aren't MAL tags
_SEMANTIC_FALLBACK: Dict[str, List[str]] = {
    "dark":       ["psychological", "horror", "gore", "suspense", "seinen"],
    "gritty":     ["gore", "military", "survival", "seinen", "psychological"],
    "bleak":      ["psychological", "horror", "drama", "seinen"],
    "sad":        ["drama", "romance", "slice of life"],
    "funny":      ["comedy", "parody", "gag humor"],
    "scary":      ["horror", "supernatural", "suspense", "mystery"],
    "emotional":  ["drama", "romance", "slice of life"],
    "epic":       ["action", "adventure", "fantasy", "military"],
    "slow":       ["slice of life", "iyashikei", "drama"],
    "cozy":       ["iyashikei", "slice of life", "cgdct"],
    "chill":      ["iyashikei", "slice of life", "comedy"],
    "relaxing":   ["iyashikei", "slice of life"],
    "comfort":    ["iyashikei", "slice of life", "comedy"],
    "cute":       ["cgdct", "slice of life", "school", "comedy"],
    "complex":    ["psychological", "mystery", "suspense", "avant garde"],
    "feel-good":  ["iyashikei", "slice of life", "comedy"],
    "violent":    ["action", "gore", "survival", "seinen"],
    "romantic":   ["romance", "shoujo", "romantic subtext"],
    "futuristic": ["sci-fi", "mecha", "space", "time travel"],
    "magical":    ["mahou shoujo", "fantasy", "supernatural", "mythology"],
    "wholesome":  ["iyashikei", "slice of life", "cgdct", "childcare"],
    "melancholy": ["drama", "psychological", "iyashikei"],
    "uplifting":  ["sports", "comedy", "adventure"],
    "depressing": ["drama", "psychological", "horror"],
    "happy":      ["comedy", "slice of life", "iyashikei"],
    "thriller":   ["suspense", "mystery", "psychological"],
    "thrilling":  ["suspense", "mystery", "psychological"],
    "crime":      ["organized crime", "detective", "mystery", "seinen"],
    "historical": ["historical", "samurai", "military"],
    "school":     ["school", "comedy", "slice of life"],
    "sports":     ["sports", "team sports", "combat sports"],
    "music":      ["performing arts", "showbiz", "idols (female)"],
    "cooking":    ["gourmet", "slice of life"],
    "game":       ["strategy game", "high stakes game", "video game"],
    "isekai":     ["isekai", "fantasy", "reincarnation"],
    "vampire":    ["vampire", "supernatural", "horror"],
    "robot":      ["mecha", "sci-fi"],
    "magic":      ["mahou shoujo", "fantasy", "mythology"],
}

_FORMAT_PRIORITY = {
    "tv": 6,
    "manga": 6,
    "manhwa": 5,
    "manhua": 5,
    "movie": 4,
    "ona": 3,
    "light_novel": 3,
    "novel": 3,
    "ova": 2,
    "one_shot": 2,
    "special": 1,
    "doujinshi": 1,
    "music": 0,
}

_TITLE_NORM_RE = re.compile(r"[^a-z0-9]+")


def _clean_tag(raw: str) -> str:
    return re.sub(r"[\[\]'\"\\]", "", str(raw)).strip().lower()


def _normalize_title(text: str) -> str:
    return _TITLE_NORM_RE.sub(" ", str(text or "").lower()).strip()


def _load_dataset(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return next((v for v in data.values() if isinstance(v, list)), [])
    return []


@lru_cache(maxsize=2)
def _get_dataset_cached(media_type: str) -> Tuple[dict, ...]:
    path = _ANIME_PATH if media_type == "anime" else _MANGA_PATH
    return tuple(_load_dataset(path))


def _build_pmi_index(entries: Tuple[dict, ...]) -> Dict[str, List[Tuple[str, float]]]:
    """
    Build a PMI-scored tag affinity index:
        PMI(a, b) = log2( P(a, b) / (P(a) * P(b)) )

    Only keeps pairs with co-occurrence >= _MIN_COOCCUR and PMI >= _MIN_PMI.
    """
    n = max(len(entries), 1)
    doc_freq: Counter = Counter()
    co_freq: Dict[str, Counter] = defaultdict(Counter)

    for entry in entries:
        raw = list(entry.get("tags", []) or []) + list(entry.get("genres", []) or [])
        clean_set = {
            _clean_tag(t) for t in raw
            if _clean_tag(t) and _clean_tag(t) not in _SOURCE_TAGS
        }
        for a in clean_set:
            doc_freq[a] += 1
            for b in clean_set:
                if a != b:
                    co_freq[a][b] += 1

    index: Dict[str, List[Tuple[str, float]]] = {}
    for a, neighbors in co_freq.items():
        pa = doc_freq[a] / n
        if pa <= 0:
            continue
        scored = []
        for b, cnt in neighbors.items():
            if cnt < _MIN_COOCCUR:
                continue
            pb = doc_freq[b] / n
            pab = cnt / n
            pmi = math.log2(pab / (pa * pb))
            if pmi >= _MIN_PMI:
                # Dampen extreme PMI from ultra-tiny tags with mild log-count weighting
                score = pmi * math.log1p(cnt)
                scored.append((b, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        index[a] = scored

    return index


@lru_cache(maxsize=2)
def _get_index(media_type: str) -> Dict[str, List[Tuple[str, float]]]:
    return _build_pmi_index(_get_dataset_cached(media_type))


def _top_related(tag: str, index: Dict[str, List[Tuple[str, float]]], n: int) -> List[str]:
    return [t for t, _ in index.get(tag.lower(), [])[:n]]


def expand_tags(tags: List[str], media_type: str = "anime", top_n: int = _TOP_N_RELATED) -> List[str]:
    """
    Expand user tags using PMI-ranked dataset affinities + semantic mood fallback.

    Always preserves original tags first, returns deduplicated list.
    """
    index = _get_index(media_type)
    expanded: List[str] = []
    seen = set()

    for t in tags:
        tl = _clean_tag(t)
        if tl and tl not in seen:
            seen.add(tl)
            expanded.append(tl)

    for tag in list(expanded):
        # Mood words use the curated semantic map first for precision
        if tag in _SEMANTIC_FALLBACK and not index.get(tag):
            related = _SEMANTIC_FALLBACK[tag][:top_n]
        else:
            related = _top_related(tag, index, top_n)
            if not related:
                related = _SEMANTIC_FALLBACK.get(tag, [])[:top_n]

        for r in related:
            rl = _clean_tag(r)
            if rl and rl not in _SOURCE_TAGS and rl not in _NO_AUTO_EXPAND and rl not in seen:
                seen.add(rl)
                expanded.append(rl)

    return expanded


def find_reference_entry(reference: str, media_type: str = "anime") -> Optional[dict]:
    """
    Locate the canonical base entry for a reference title across all title fields
    (title, title_english, title_japanese, title_synonyms).

    Match priority:
      3 = exact normalized match
      2 = word-boundary prefix match (e.g. "attack on titan" -> "attack on titan season ...")
      1 = substring match

    Tie-break:
      base format priority (tv/manga > movie > ona > ova > special > music)
      → earliest start_year
      → highest members
    """
    if not reference or not reference.strip():
        return None

    ref_raw = reference.strip().lower()
    ref_norm = _normalize_title(ref_raw)
    if not ref_norm:
        return None

    entries = _get_dataset_cached(media_type)
    best_entry: Optional[dict] = None
    best_key = None

    for entry in entries:
        variants = [
            entry.get("title", ""),
            entry.get("title_english", ""),
            entry.get("title_japanese", ""),
        ] + list(entry.get("title_synonyms", []) or [])

        match_tier = 0
        for v in variants:
            if not v:
                continue
            vl = str(v).strip().lower()
            vn = _normalize_title(vl)
            if not vn:
                continue
            if vl == ref_raw or vn == ref_norm:
                match_tier = 3
                break
            if vn.startswith(ref_norm + " ") or (len(ref_norm) >= 4 and re.search(rf"\b{re.escape(ref_norm)}\b", vn)):
                if match_tier < 2:
                    match_tier = 2
            elif len(ref_norm) >= 4 and ref_norm in vn:
                if match_tier < 1:
                    match_tier = 1

        if match_tier == 0:
            continue

        fmt = str(entry.get("type", "") or "").lower()
        fmt_prio = _FORMAT_PRIORITY.get(fmt, 0)
        year = entry.get("start_year")
        year_key = -(int(year) if year else 9999)
        members = int(entry.get("members") or entry.get("popularity") or 0)
        # Prefer exact title length match when two exact/prefix matches share format
        key = (match_tier, fmt_prio, year_key, members)

        if best_key is None or key > best_key:
            best_key = key
            best_entry = entry

    return best_entry


def get_reference_tags(reference: str, media_type: str = "anime") -> List[str]:
    """Return clean content tags for the canonical reference entry (or [])."""
    match = find_reference_entry(reference, media_type=media_type)
    if not match:
        return []
    raw = list(match.get("tags", []) or []) + list(match.get("genres", []) or [])
    seen = set()
    out = []
    for t in raw:
        tl = _clean_tag(t)
        if tl and tl not in _SOURCE_TAGS and tl not in seen:
            seen.add(tl)
            out.append(tl)
    return out
