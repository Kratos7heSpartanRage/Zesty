"""
clean_datasets.py — Repair and enrich refined_anime_dataset.json & refined_manga_dataset.json
in place using the existing local anime.csv and manga.csv (no external API calls).

Fixes:
  - Strips bracket artifacts, empty strings, and adaptation-source labels from tags
  - Separates clean lists: genres, themes, demographics, tags (union of the three)
  - Stores source separately (anime only)
  - Backfills title_english, title_japanese, title_synonyms for manga (from manga.csv)
  - Adds members (real MAL member count), start_year (for canonical Season-1 tie-breaking),
    and mal_id
  - Strips "[Written by MAL Rewrite]" and "(Source: ...)" boilerplate from synopses

Usage (from project root):
    ./.venv/bin/python scripts/clean_datasets.py
"""

import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

_MAL_REWRITE_RE = re.compile(r"\s*\[Written by MAL Rewrite\]\s*", re.IGNORECASE)
_SOURCE_TAIL_RE = re.compile(r"\s*\(Source:\s*[^)]+\)\s*$", re.IGNORECASE)
_BRACKET_NOISE_RE = re.compile(r"[\[\]'\"\\]")
_YEAR_RE = re.compile(r"^(\d{4})")


def _parse_list_field(val: Any) -> List[str]:
    """Parse a CSV stringified Python list (or actual list) into clean lowercase strings."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    if isinstance(val, list):
        raw_items = val
    else:
        s = str(val).strip()
        if not s or s == "[]":
            return []
        try:
            parsed = ast.literal_eval(s)
            raw_items = parsed if isinstance(parsed, list) else [parsed]
        except (ValueError, SyntaxError):
            raw_items = [part for part in s.split(",")]

    seen = set()
    cleaned = []
    for item in raw_items:
        t = _BRACKET_NOISE_RE.sub("", str(item)).strip().lower()
        t = re.sub(r"\s+", " ", t)
        if t and t not in seen:
            seen.add(t)
            cleaned.append(t)
    return cleaned


def _parse_synonyms(val: Any) -> List[str]:
    """Parse title_synonyms preserving clean casing (for display/matching)."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    if isinstance(val, list):
        raw_items = val
    else:
        s = str(val).strip()
        if not s or s == "[]":
            return []
        try:
            parsed = ast.literal_eval(s)
            raw_items = parsed if isinstance(parsed, list) else [parsed]
        except (ValueError, SyntaxError):
            raw_items = [part for part in s.split(",")]

    seen = set()
    out = []
    for item in raw_items:
        t = re.sub(r"^\s*[\[\]'\"]+|[\[\]'\"]+\s*$", "", str(item)).strip()
        if t and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out


def _clean_text(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = str(val).strip()
    if s.lower() == "nan":
        return ""
    return s


def _clean_synopsis(val: Any) -> str:
    s = _clean_text(val)
    if not s:
        return ""
    s = _MAL_REWRITE_RE.sub(" ", s)
    s = _SOURCE_TAIL_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _extract_year(date_val: Any, year_val: Any = None) -> Optional[int]:
    if year_val is not None and not (isinstance(year_val, float) and pd.isna(year_val)):
        try:
            y = int(float(year_val))
            if 1900 <= y <= 2100:
                return y
        except (ValueError, TypeError):
            pass
    if date_val is not None and not (isinstance(date_val, float) and pd.isna(date_val)):
        m = _YEAR_RE.match(str(date_val).strip())
        if m:
            return int(m.group(1))
    return None


def _build_lookup(df: pd.DataFrame) -> Dict[str, List[Dict]]:
    """Group CSV rows by lowercased title so duplicate titles pick the best match."""
    idx: Dict[str, List[Dict]] = {}
    for row in df.to_dict(orient="records"):
        key = _clean_text(row.get("title")).lower()
        if key:
            idx.setdefault(key, []).append(row)
    return idx


def _match_csv_row(entry: Dict, lookup: Dict[str, List[Dict]]) -> Optional[Dict]:
    title_key = _clean_text(entry.get("title")).lower()
    candidates = lookup.get(title_key)
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    # Disambiguate by type and closest score, then highest members
    target_type = _clean_text(entry.get("type")).lower()
    target_score = float(entry.get("score") or 0.0)

    def _rank(r: Dict):
        rtype = _clean_text(r.get("type")).lower()
        rscore = r.get("score")
        rscore_f = float(rscore) if rscore is not None and not pd.isna(rscore) else -1.0
        rmemb = r.get("members")
        rmemb_f = float(rmemb) if rmemb is not None and not pd.isna(rmemb) else 0.0
        return (
            1 if rtype == target_type else 0,
            -abs(rscore_f - target_score) if rscore_f >= 0 else -99.0,
            rmemb_f,
        )

    return max(candidates, key=_rank)


def _clean_media(media_type: str, csv_name: str, json_name: str, id_col: str) -> None:
    print(f"\n=== Cleaning {media_type} ===")
    json_path = DATA_DIR / json_name
    csv_path = DATA_DIR / csv_name

    existing = json.loads(json_path.read_text(encoding="utf-8"))
    df = pd.read_csv(csv_path)
    lookup = _build_lookup(df)

    cleaned_entries: List[Dict] = []
    matched = 0
    empty_tags_before = 0
    empty_tags_after = 0
    source_tags_removed = 0
    backfilled_eng = 0

    for entry in existing:
        old_tags = entry.get("tags") or []
        empty_tags_before += sum(1 for t in old_tags if not _BRACKET_NOISE_RE.sub("", str(t)).strip())

        row = _match_csv_row(entry, lookup)
        if row is not None:
            matched += 1
            genres = _parse_list_field(row.get("genres"))
            themes = _parse_list_field(row.get("themes"))
            demographics = _parse_list_field(row.get("demographics"))
            source = _clean_text(row.get("source")).lower() if "source" in row else ""
            title_eng = _clean_text(row.get("title_english"))
            title_jp = _clean_text(row.get("title_japanese"))
            synonyms = _parse_synonyms(row.get("title_synonyms"))
            members_val = row.get("members")
            members = int(members_val) if members_val is not None and not pd.isna(members_val) else 0
            start_year = _extract_year(row.get("start_date"), row.get("start_year"))
            mal_id = int(row[id_col]) if row.get(id_col) is not None and not pd.isna(row.get(id_col)) else None
            entry_type = _clean_text(row.get("type")).lower() or _clean_text(entry.get("type")).lower()
            synopsis = _clean_synopsis(row.get("synopsis") or entry.get("synopsis"))
            score_raw = row.get("score")
            score = round(float(score_raw), 2) if score_raw is not None and not pd.isna(score_raw) else float(entry.get("score") or 0.0)
            image = _clean_text(entry.get("image") or row.get("main_picture"))
        else:
            genres = _parse_list_field(entry.get("genres"))
            themes = []
            demographics = []
            source = ""
            title_eng = _clean_text(entry.get("title_english"))
            title_jp = _clean_text(entry.get("title_japanese"))
            synonyms = _parse_synonyms(entry.get("title_synonyms"))
            members = int(float(entry.get("popularity") or 0))
            start_year = None
            mal_id = None
            entry_type = _clean_text(entry.get("type")).lower()
            synopsis = _clean_synopsis(entry.get("synopsis"))
            score = round(float(entry.get("score") or 0.0), 2)
            image = _clean_text(entry.get("image"))

        if media_type == "manga" and title_eng:
            backfilled_eng += 1

        # Clean union of content tags only (no adaptation source, no empty strings)
        seen = set()
        tags = []
        for t in genres + themes + demographics:
            if t and t not in seen:
                seen.add(t)
                tags.append(t)

        if source:
            source_tags_removed += 1

        empty_tags_after += sum(1 for t in tags if not t)

        cleaned_entries.append({
            "mal_id": mal_id,
            "title": _clean_text(entry.get("title")),
            "title_english": title_eng,
            "title_japanese": title_jp,
            "title_synonyms": synonyms,
            "type": entry_type,
            "source": source,
            "genres": genres,
            "themes": themes,
            "demographics": demographics,
            "tags": tags,
            "score": score,
            "members": members,
            "popularity": float(entry.get("popularity") or members),
            "start_year": start_year,
            "length": _clean_text(entry.get("length")),
            "synopsis": synopsis,
            "image": image,
        })

    json_path.write_text(
        json.dumps(cleaned_entries, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"  Entries: {len(cleaned_entries):,} (matched to CSV: {matched:,})")
    print(f"  Empty tags: {empty_tags_before:,} -> {empty_tags_after:,}")
    print(f"  Source separated into 'source' field: {source_tags_removed:,} entries")
    if media_type == "manga":
        print(f"  Backfilled manga title_english: {backfilled_eng:,}")
    print(f"  Wrote {json_path} ({json_path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    _clean_media("anime", "anime.csv", "refined_anime_dataset.json", "anime_id")
    _clean_media("manga", "manga.csv", "refined_manga_dataset.json", "manga_id")
    print("\nDataset cleaning complete.")


if __name__ == "__main__":
    main()
