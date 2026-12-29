"""
recommender.py — Calibrated Hybrid Recommendation Engine for Zesty.

Combines five properly-normalized signals:
    1. Semantic Similarity   — Sentence-BERT (all-MiniLM-L6-v2) cosine, percentile-scaled to [0, 1]
    2. IDF Tag Overlap       — IDF-weighted cosine over canonical multi-word tags
                               (separating core user tags, reference tags, and expanded tags)
    3. Bayesian Quality      — Score smoothed with member-count prior, scaled to [0, 1]
    4. Log Popularity        — log1p(members) scaled to [0, 1]
    5. Format Multiplier     — Excludes music videos and penalizes OVAs/specials unless requested

Additional fixes:
    - Multi-field canonical reference lookup (title, title_english, title_japanese, title_synonyms)
      tie-broken by base format → earliest start_year → highest members
    - Full franchise exclusion for the reference title
    - Franchise clustering that promotes the canonical entry point (Season 1 / base TV / manga)
      instead of recommending sequels, Final Seasons, or specials
    - Clean fallback when a reference title is not found (never matches random phonetic titles)

Contract:
    model.recommend(input_data: dict) -> list[dict]
"""

import ast
import math
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Set, Tuple

import httpx
import numpy as np
import pandas as pd


class _HFInferenceEncoder:
    """Lightweight query encoder backed by the Hugging Face Inference API."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", timeout: float = 15.0):
        repo_id = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
        self.repo_id = repo_id
        self.endpoint = (
            f"https://router.huggingface.co/hf-inference/models/"
            f"{repo_id}/pipeline/feature-extraction"
        )
        self.timeout = timeout
        self._cache: Dict[str, np.ndarray] = {}

    def _token(self) -> str:
        return (
            os.getenv("HF_TOKEN")
            or os.getenv("HUGGINGFACE_API_TOKEN")
            or ""
        ).strip()

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        missing = [t for t in texts if t not in self._cache]
        if missing:
            headers = {"Content-Type": "application/json"}
            token = self._token()
            if token:
                headers["Authorization"] = f"Bearer {token}"

            resp = httpx.post(
                self.endpoint,
                headers=headers,
                json={"inputs": missing, "options": {"wait_for_model": True}},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            arr = np.asarray(resp.json(), dtype=np.float32)

            if arr.ndim == 1:
                arr = arr[np.newaxis, :]
            elif arr.ndim == 3:
                arr = arr.mean(axis=1)

            if len(arr) != len(missing):
                raise ValueError(f"Expected {len(missing)} embeddings, got {len(arr)}")

            if len(self._cache) > 256:
                self._cache.clear()
            for text, vec in zip(missing, arr):
                self._cache[text] = vec

        return np.stack([self._cache[t] for t in texts], axis=0)


_SOURCE_TAGS = {
    "4_koma_manga", "book", "card_game", "game", "light_novel", "manga",
    "mixed_media", "novel", "original", "other", "picture_book", "radio",
    "visual_novel", "web_manga", "web_novel",
}

_ANIME_FORMAT_MULT = {
    "tv": 1.00,
    "movie": 0.95,
    "ona": 0.90,
    "ova": 0.60,
    "special": 0.52,
    "music": 0.00,
}

_MANGA_FORMAT_MULT = {
    "manga": 1.00,
    "manhwa": 1.00,
    "manhua": 1.00,
    "light_novel": 0.88,
    "novel": 0.88,
    "one_shot": 0.68,
    "doujinshi": 0.45,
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

_SUFFIX_RE = re.compile(
    r"(?:"
    r"\s*[\(\[]?(?:"
    r"season\s*\d+|s\d+|part\s*\d+|cour\s*\d+|"
    r"\d+(?:st|nd|rd|th)\s+season|"
    r"final\s+(?:season|arc|chapter|act|movie|stage)|"
    r"after\s+story|another\s+story|"
    r"special\s+edition|specials?(?:\s+\d+)?|"
    r"ova(?:\s*\d+)?|ona(?:\s*\d+)?|"
    r"movie(?:\s*\d+)?|film(?:\s*\d+)?|the\s+movie|"
    r"recaps?(?:\s*\d+)?|summary|rewrite|re-cut|"
    r"kanketsu-hen|sennen\s+kessen-hen|prologue|epilogue|picture\s+drama|"
    r"mini\s+anime|encore|bangaichi|gaiden|"
    r"r2|r3|ii|iii|iv|v|vi|vii|viii|"
    r"'\s*$"
    r")[\)\]]?"
    r"|\s+\d+\s*"
    r")$",
    re.IGNORECASE,
)

_SYMBOL_SPLIT_RE = re.compile(r"[◆◇♥♡★☆♪✦]")
_COLON_SUBTITLE_RE = re.compile(r":\s+\S.*$")
_TITLE_NORM_RE = re.compile(r"[^a-z0-9]+")
_BRACKET_NOISE_RE = re.compile(r"[\[\]'\"\\]")
_EXPLICIT_SEQ_RE = re.compile(
    r"(?:\b\d+(?:st|nd|rd|th)\s+season\b|\bseason\s*[2-9]\b|\bfinal\s+season\b|"
    r"\bkanketsu-hen\b|\bpart\s*[2-9]\b|\bmovie\s*[2-9]\b|\bova\b|\bspecial(?:s|\s+\d+)?\b|"
    r"\brecap\b|◆|\bbook\s+of\s+(?:murder|circus|the\s+atlantic)\b|"
    r"\bsennen\s+kessen-hen\b|\bheart\s+of\s+gold\b|\bafter\s+story\b|"
    r"\bshirogane\s+no\s+tamashii-hen\b|\bshunmuki\b|\brou\b)",
    re.IGNORECASE,
)


def _normalize_title(text: str) -> str:
    return _TITLE_NORM_RE.sub(" ", str(text or "").lower()).strip()


def _clean_tag_list(raw) -> List[str]:
    """Parse any tag/genre value into a clean deduplicated list of multi-word tags."""
    if raw is None:
        return []
    if isinstance(raw, list):
        items = raw
    else:
        s = str(raw).strip()
        if not s or s == "[]":
            return []
        try:
            parsed = ast.literal_eval(s)
            items = parsed if isinstance(parsed, list) else [parsed]
        except (ValueError, SyntaxError):
            items = s.split(",")
    out = []
    seen = set()
    for item in items:
        t = _BRACKET_NOISE_RE.sub("", str(item)).strip().lower()
        t = re.sub(r"\s+", " ", t)
        if t and t not in _SOURCE_TAGS and t not in seen:
            seen.add(t)
            out.append(t)
    return out


class ZestyRecommender:
    """
    Calibrated Hybrid Recommendation Engine.

    Keeps Sentence-BERT model `all-MiniLM-L6-v2` (lazy-loaded on query, cached via
    preload_encoder() at server startup so queries have zero cold-start lag).
    """

    def __init__(self, data_list, model_name="all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._encoder = None

        self.df = pd.DataFrame(data_list).reset_index(drop=True)
        n = len(self.df)

        for col, default in [
            ("title_english", ""),
            ("title_japanese", ""),
            ("title_synonyms", None),
            ("genres", None),
            ("themes", None),
            ("demographics", None),
            ("tags", None),
            ("type", ""),
            ("synopsis", ""),
            ("image", ""),
            ("score", 0.0),
            ("members", 0),
            ("popularity", 0.0),
            ("start_year", None),
            ("mal_id", None),
        ]:
            if col not in self.df.columns:
                self.df[col] = default

        tag_lists: List[List[str]] = []
        genre_lists: List[List[str]] = []
        theme_lists: List[List[str]] = []

        for _, row in self.df.iterrows():
            g = _clean_tag_list(row.get("genres"))
            th = _clean_tag_list(row.get("themes"))
            dm = _clean_tag_list(row.get("demographics"))
            tg = _clean_tag_list(row.get("tags"))
            merged = list(dict.fromkeys(g + th + dm + tg))
            genre_lists.append(g)
            theme_lists.append(th + [x for x in dm if x not in th])
            tag_lists.append(merged)

        self.df["clean_genre_list"] = genre_lists
        self.df["clean_theme_list"] = theme_lists
        self.df["clean_tag_list"] = tag_lists
        self.tag_sets: List[frozenset] = [frozenset(tl) for tl in tag_lists]

        df_counts: Counter = Counter()
        for ts in self.tag_sets:
            for t in ts:
                df_counts[t] += 1
        self.tag_idf: Dict[str, float] = {
            t: math.log((n + 1) / (cnt + 1)) + 1.0
            for t, cnt in df_counts.items()
        }
        self.item_tag_norms = np.array([
            math.sqrt(sum(self.tag_idf.get(t, 1.0) ** 2 for t in ts)) or 1.0
            for ts in self.tag_sets
        ], dtype=np.float32)

        self.tag_to_indices: Dict[str, np.ndarray] = {}
        inv: Dict[str, List[int]] = defaultdict(list)
        for idx, ts in enumerate(self.tag_sets):
            for t in ts:
                inv[t].append(idx)
        for t, idxs in inv.items():
            self.tag_to_indices[t] = np.array(idxs, dtype=np.int32)

        self.title_variants_norm: List[List[str]] = []
        self.franchise_keys: List[str] = []
        self.formats: List[str] = []
        self.years: List[int] = []

        members_arr = []
        for idx, row in self.df.iterrows():
            title = str(row.get("title") or "").strip()
            t_eng = str(row.get("title_english") or "").strip()
            t_jp = str(row.get("title_japanese") or "").strip()
            syns = row.get("title_synonyms") or []
            if not isinstance(syns, list):
                syns = []

            variants = [v for v in ([title, t_eng, t_jp] + syns) if v and str(v).lower() != "nan"]
            self.title_variants_norm.append([_normalize_title(v) for v in variants if _normalize_title(v)])

            fmt = str(row.get("type") or "").strip().lower()
            self.formats.append(fmt)

            yr = row.get("start_year")
            try:
                yr_i = int(float(yr)) if yr is not None and not pd.isna(yr) else 9999
            except (ValueError, TypeError):
                yr_i = 9999
            self.years.append(yr_i)

            mem = row.get("members")
            if mem is None or (isinstance(mem, float) and pd.isna(mem)) or float(mem) <= 0:
                mem = row.get("popularity") or 0
            members_arr.append(max(float(mem), 0.0))

            self.franchise_keys.append(self._base_title(title))

        self.members = np.array(members_arr, dtype=np.float32)

        self.canonical_by_franchise: Dict[str, int] = {}
        best_fkey_rank: Dict[str, Tuple[int, int, float]] = {}
        for idx in range(n):
            fk = self.franchise_keys[idx]
            if not fk:
                continue
            rank = (
                _FORMAT_PRIORITY.get(self.formats[idx], 0),
                -self.years[idx],
                float(self.members[idx]),
            )
            if fk not in best_fkey_rank or rank > best_fkey_rank[fk]:
                best_fkey_rank[fk] = rank
                self.canonical_by_franchise[fk] = idx

        self._build_prefix_canonicals()

        self.canonical_by_eng_root: Dict[str, int] = {}
        best_ekey_rank: Dict[str, Tuple[int, int, float]] = {}
        for idx in range(n):
            t_eng = str(self.df.at[idx, "title_english"] or "").strip()
            if not t_eng or t_eng.lower() == "nan":
                continue
            ek = self._base_title(t_eng)
            if not ek or len(ek) < 3:
                continue
            rank = (
                _FORMAT_PRIORITY.get(self.formats[idx], 0),
                -self.years[idx],
                float(self.members[idx]),
            )
            if ek not in best_ekey_rank or rank > best_ekey_rank[ek]:
                best_ekey_rank[ek] = rank
                self.canonical_by_eng_root[ek] = idx

        raw_scores = pd.to_numeric(self.df["score"], errors="coerce").fillna(0.0).values.astype(np.float32)
        self.raw_scores = raw_scores

        valid_mask = raw_scores > 0
        c_mean = float(raw_scores[valid_mask].mean()) if valid_mask.any() else 7.0
        nonzero_mem = self.members[self.members > 0]
        m_prior = float(np.percentile(nonzero_mem, 75)) if len(nonzero_mem) else 1000.0
        v = self.members
        bayes = (v / (v + m_prior)) * raw_scores + (m_prior / (v + m_prior)) * c_mean
        b_min, b_max = float(np.percentile(bayes, 1)), float(np.percentile(bayes, 99.8))
        self.quality_norm = np.clip((bayes - b_min) / max(b_max - b_min, 1e-6), 0.0, 1.0).astype(np.float32)

        log_pop = np.log1p(self.members)
        p_min, p_max = float(np.percentile(log_pop, 1)), float(log_pop.max())
        self.pop_norm = np.clip((log_pop - p_min) / max(p_max - p_min, 1e-6), 0.0, 1.0).astype(np.float32)

        metadata_texts = []
        for idx, row in self.df.iterrows():
            title = str(row.get("title") or "").strip()
            t_eng = str(row.get("title_english") or "").strip()
            title_part = f"{title} ({t_eng})" if t_eng and t_eng.lower() != title.lower() and t_eng.lower() != "nan" else title
            genres_str = ", ".join(genre_lists[idx])
            themes_str = ", ".join(theme_lists[idx])
            syn = str(row.get("synopsis") or "").strip()
            parts = [title_part]
            if genres_str:
                parts.append(f"Genres: {genres_str}")
            if themes_str:
                parts.append(f"Themes: {themes_str}")
            if syn and syn.lower() != "nan":
                parts.append(syn)
            metadata_texts.append(". ".join(parts))

        self.df["metadata"] = metadata_texts

        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(model_name)
        emb = encoder.encode(metadata_texts, show_progress_bar=True, batch_size=64)
        emb = np.asarray(emb, dtype=np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.embeddings = emb / norms


    def _get_encoder(self):
        if self._encoder is None:
            backend = os.getenv("EMBEDDING_BACKEND", "auto").strip().lower()
            if backend == "hf_inference":
                self._encoder = _HFInferenceEncoder(self.model_name)
                return self._encoder
            try:
                from sentence_transformers import SentenceTransformer
                try:
                    self._encoder = SentenceTransformer(self.model_name, local_files_only=True)
                except Exception:
                    self._encoder = SentenceTransformer(self.model_name)
            except ImportError:
                if backend == "local":
                    raise
                self._encoder = _HFInferenceEncoder(self.model_name)
        return self._encoder

    def _encode_query(self, text: str) -> Optional[np.ndarray]:
        try:
            enc = self._get_encoder()
            vec = np.asarray(enc.encode([text])[0], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm == 0.0:
                return None
            return vec / norm
        except Exception as exc:
            print(f"[recommender] Query embedding unavailable ({exc}); using non-semantic signals.")
            return None

    def preload_encoder(self):
        """Warm up the encoder at FastAPI startup."""
        backend = os.getenv("EMBEDDING_BACKEND", "auto").strip().lower()
        if backend == "hf_inference":
            self._encoder = _HFInferenceEncoder(self.model_name)
            return self._encoder
        return self._get_encoder()


    @classmethod
    def _base_title(cls, title: str) -> str:
        """
        Reduce a title to its franchise root for deduplication & canonical selection.
        Preserves mid-word colons/semicolons like "Re:Zero", "Steins;Gate", "Id:Invaded".
        """
        t = str(title or "").strip()
        if not t:
            return ""

        t = _SYMBOL_SPLIT_RE.split(t)[0].strip()

        prev = None
        while prev != t:
            prev = t
            t = _SUFFIX_RE.sub("", t).strip()

        t = _COLON_SUBTITLE_RE.sub("", t).strip()

        prev = None
        while prev != t:
            prev = t
            t = _SUFFIX_RE.sub("", t).strip()

        t = re.sub(r"[\-–—:!?.~]+$", "", t).strip()
        return _normalize_title(t)


    def _find_reference_index(self, reference: str) -> Optional[int]:
        """
        Find the canonical base entry index for a reference title across all title
        fields (romaji, english, japanese, synonyms).
        """
        if not reference or not reference.strip():
            return None

        ref_norm = _normalize_title(reference)
        if not ref_norm:
            return None

        best_idx: Optional[int] = None
        best_key = None

        for idx, norm_variants in enumerate(self.title_variants_norm):
            match_tier = 0
            for vn in norm_variants:
                if vn == ref_norm:
                    match_tier = 3
                    break
                if vn.startswith(ref_norm + " ") or (
                    len(ref_norm) >= 4 and re.search(rf"\b{re.escape(ref_norm)}\b", vn)
                ):
                    if match_tier < 2:
                        match_tier = 2
                elif len(ref_norm) >= 4 and ref_norm in vn:
                    if match_tier < 1:
                        match_tier = 1

            if match_tier == 0:
                continue

            key = (
                match_tier,
                _FORMAT_PRIORITY.get(self.formats[idx], 0),
                -self.years[idx],
                float(self.members[idx]),
            )
            if best_key is None or key > best_key:
                best_key = key
                best_idx = idx

        return best_idx


    def _compute_weighted_tag_cosine(self, query_tag_weights: Dict[str, float]) -> np.ndarray:
        """Compute IDF-weighted cosine similarity between query tags and all items."""
        scores = np.zeros(len(self.df), dtype=np.float32)
        if not query_tag_weights:
            return scores

        q_sq = 0.0
        for tag, w in query_tag_weights.items():
            tl = tag.strip().lower()
            if not tl or tl in _SOURCE_TAGS or w <= 0:
                continue
            idf = self.tag_idf.get(tl, 0.0)
            if idf == 0.0:
                continue
            qw = w * idf
            q_sq += qw * qw
            idxs = self.tag_to_indices.get(tl)
            if idxs is not None:
                scores[idxs] += qw * idf

        if q_sq <= 0.0:
            return scores

        q_norm = math.sqrt(q_sq)
        return np.clip(scores / (q_norm * self.item_tag_norms), 0.0, 1.0)

    def _compute_core_coverage(self, core_tags: List[str]) -> np.ndarray:
        """Fraction of valid catalog core tags matched by each item (in [0, 1])."""
        valid_core = [t.strip().lower() for t in core_tags if t.strip().lower() in self.tag_to_indices]
        if not valid_core:
            return np.ones(len(self.df), dtype=np.float32)
        hits = np.zeros(len(self.df), dtype=np.float32)
        for t in valid_core:
            hits[self.tag_to_indices[t]] += 1.0
        return hits / float(len(valid_core))


    def _format_multipliers(self, media_type: str, requested_formats: List[str]) -> np.ndarray:
        base_map = _MANGA_FORMAT_MULT if media_type == "manga" else _ANIME_FORMAT_MULT
        req = {f.lower() for f in (requested_formats or [])}
        mults = np.ones(len(self.df), dtype=np.float32)
        for idx, fmt in enumerate(self.formats):
            if req:
                if fmt in req:
                    mults[idx] = 1.05
                elif fmt == "music":
                    mults[idx] = 0.0
                else:
                    mults[idx] = base_map.get(fmt, 0.8) * 0.70
            else:
                mults[idx] = base_map.get(fmt, 0.85)
        return mults


    @staticmethod
    def _scale_01(arr: np.ndarray) -> np.ndarray:
        if len(arr) == 0:
            return arr
        lo = float(np.percentile(arr, 5))
        hi = float(np.percentile(arr, 99.9))
        if hi - lo < 1e-6:
            return np.zeros_like(arr)
        return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


    def _build_prefix_canonicals(self) -> None:
        """
        Group longer titles that begin with a known base TV/manga normalized title
        (>= 12 chars, >= 2 words, sharing >= 2 tags) under the base entry's
        franchise key so sequels like '. Zoku', '. Kan', 'Kai', 'Gou', 'Futakomori'
        collapse to Season 1 cleanly.
        """
        norm_to_base_idx: Dict[str, int] = {}
        for idx, fk in enumerate(self.franchise_keys):
            if not fk or len(fk) < 12 or " " not in fk:
                continue
            if self.formats[idx] not in ("tv", "manga", "manhwa", "manhua"):
                continue
            prev = norm_to_base_idx.get(fk)
            if prev is None:
                norm_to_base_idx[fk] = idx
            else:
                cur_rank = (-self.years[idx], float(self.members[idx]))
                prev_rank = (-self.years[prev], float(self.members[prev]))
                if cur_rank > prev_rank:
                    norm_to_base_idx[fk] = idx

        if not norm_to_base_idx:
            return

        by_head: Dict[Tuple[str, str], List[str]] = defaultdict(list)
        for fk in norm_to_base_idx:
            parts = fk.split(" ")
            by_head[(parts[0], parts[1])].append(fk)
        for head in by_head:
            by_head[head].sort(key=len)

        for idx, fk in enumerate(self.franchise_keys):
            parts = fk.split(" ")
            if len(parts) < 3:
                continue
            cands = by_head.get((parts[0], parts[1]))
            if not cands:
                continue
            for base_fk in cands:
                if len(base_fk) >= len(fk):
                    break
                if fk.startswith(base_fk + " "):
                    base_idx = norm_to_base_idx[base_fk]
                    if base_idx == idx:
                        continue
                    if len(self.tag_sets[idx] & self.tag_sets[base_idx]) >= 2:
                        self.franchise_keys[idx] = base_fk
                        self.canonical_by_franchise[base_fk] = self.canonical_by_franchise.get(base_fk, base_idx)
                        break

    def _canonicalize_index(self, idx: int) -> int:
        fk = self.franchise_keys[idx]
        c_idx = self.canonical_by_franchise.get(fk, idx)
        if idx != c_idx and self.formats[idx] == self.formats[c_idx]:
            if (
                not _EXPLICIT_SEQ_RE.search(str(self.df.at[idx, "title"] or ""))
                and self.raw_scores[idx] >= self.raw_scores[c_idx] + 0.55
                and self.members[idx] >= self.members[c_idx] * 1.25
            ):
                return idx
        if self.formats[c_idx] in ("special", "ova", "music") or _EXPLICIT_SEQ_RE.search(
            str(self.df.at[c_idx, "title"] or "")
        ):
            t_eng = str(self.df.at[idx, "title_english"] or "").strip()
            if t_eng and t_eng.lower() != "nan":
                ec = self.canonical_by_eng_root.get(self._base_title(t_eng))
                if ec is not None and _FORMAT_PRIORITY.get(self.formats[ec], 0) > _FORMAT_PRIORITY.get(self.formats[c_idx], 0):
                    return ec
        return c_idx


    def recommend(self, input_data: dict) -> List[dict]:
        """
        Produce ranked, canonical, format-aware recommendations.

        Input keys (all optional except tags):
            tags               : expanded tags list
            core_tags          : user's explicit/core tags (for precision gating)
            reference_tags     : clean tags from matched reference title
            type               : "anime" | "manga"
            reference          : reference title string (or "")
            query              : original natural-language query
            semantic_hints     : nuance phrases
            search_strategy    : "reference" | "tag_only" | "semantic" | "hybrid"
            requested_formats  : explicit formats user asked for (e.g. ["movie"])
            strictness         : "normal" | "low"
            page               : 0-indexed page number
        """
        expanded_tags = [t.strip().lower() for t in (input_data.get("tags") or []) if t and t.strip()]
        core_tags = [t.strip().lower() for t in (input_data.get("core_tags") or []) if t and t.strip()]
        reference_tags = [t.strip().lower() for t in (input_data.get("reference_tags") or []) if t and t.strip()]
        reference = str(input_data.get("reference") or "").strip()
        raw_query = str(input_data.get("query") or "").strip()
        strategy = str(input_data.get("search_strategy") or "hybrid").lower()
        semantic_hints = input_data.get("semantic_hints") or []
        media_type = str(input_data.get("type") or "anime").lower()
        requested_formats = input_data.get("requested_formats") or []
        strictness = str(input_data.get("strictness") or "normal").lower()
        page = max(int(input_data.get("page", 0)), 0)
        page_size = int(input_data.get("page_size", 24))
        page_size = min(max(page_size, 1), 50)

        n = len(self.df)

        ref_idx: Optional[int] = None
        ref_franchise_keys: Set[str] = set()
        if reference:
            ref_idx = self._find_reference_index(reference)
            if ref_idx is not None:
                ref_canon = self._canonicalize_index(ref_idx)
                ref_franchise_keys.add(self.franchise_keys[ref_idx])
                ref_franchise_keys.add(self.franchise_keys[ref_canon])
                t_eng = str(self.df.at[ref_idx, "title_english"] or "").strip()
                if t_eng and t_eng.lower() != "nan":
                    ref_franchise_keys.add(self._base_title(t_eng))
                ref_franchise_keys.discard("")

        has_valid_ref = ref_idx is not None

        if reference and not has_valid_ref:
            if core_tags or expanded_tags:
                strategy = "hybrid"
            else:
                strategy = "popular_fallback"

        raw_sem = np.zeros(n, dtype=np.float32)
        if has_valid_ref:
            ref_vec = self.embeddings[ref_idx]
            modifier_text = " ".join(core_tags + semantic_hints).strip()
            if modifier_text:
                mod_vec = self._encode_query(modifier_text)
                if mod_vec is not None:
                    q_vec = 0.72 * ref_vec + 0.28 * mod_vec
                    q_vec = q_vec / (np.linalg.norm(q_vec) or 1.0)
                    raw_sem = self.embeddings @ q_vec
                else:
                    raw_sem = self.embeddings @ ref_vec
            else:
                raw_sem = self.embeddings @ ref_vec
        elif strategy != "popular_fallback":
            q_parts = []
            if not reference and raw_query:
                q_parts.append(raw_query)
            if core_tags:
                q_parts.append(" ".join(core_tags))
            if semantic_hints:
                q_parts.append(" ".join(semantic_hints))
            if not q_parts and expanded_tags:
                q_parts.append(" ".join(expanded_tags[:8]))
            query_text = " ".join(dict.fromkeys(q_parts)).strip()
            if query_text:
                q_vec = self._encode_query(query_text)
                if q_vec is not None:
                    raw_sem = self.embeddings @ q_vec

        s_sem = self._scale_01(np.maximum(raw_sem, 0.0)) if strategy != "popular_fallback" else np.zeros(n, dtype=np.float32)

        tag_weights: Dict[str, float] = {}
        if has_valid_ref:
            ref_clean = list(self.tag_sets[ref_idx]) if not reference_tags else reference_tags
            for t in ref_clean:
                tag_weights[t] = 1.0
            for t in core_tags:
                tag_weights[t] = max(tag_weights.get(t, 0.0), 1.0)
            for t in expanded_tags:
                if t not in tag_weights:
                    tag_weights[t] = 0.25
        else:
            for t in expanded_tags:
                tag_weights[t] = 0.30
            for t in core_tags:
                tag_weights[t] = 1.0

        s_tag = self._compute_weighted_tag_cosine(tag_weights)

        fmt_mult = self._format_multipliers(media_type, requested_formats)

        if strategy == "popular_fallback":
            base_score = 0.55 * self.quality_norm + 0.45 * self.pop_norm
        else:
            weights = {
                "reference": (0.45, 0.30, 0.15, 0.10),
                "tag_only":  (0.25, 0.35, 0.22, 0.18),
                "semantic":  (0.50, 0.20, 0.17, 0.13),
                "hybrid":    (0.36, 0.34, 0.17, 0.13),
            }
            w_sem, w_tag, w_qual, w_pop = weights.get(strategy, weights["hybrid"])
            base_score = (
                w_sem * s_sem
                + w_tag * s_tag
                + w_qual * self.quality_norm
                + w_pop * self.pop_norm
            )

            if not has_valid_ref and core_tags and strictness != "low":
                core_cov = self._compute_core_coverage(core_tags)
                gate = 0.25 + 0.75 * core_cov
                base_score = base_score * gate

        final_scores = base_score * fmt_mult

        req_set = {f.lower() for f in (requested_formats or [])}
        if not (req_set & {"special", "ova", "movie"}):
            seq_penalty = np.array([
                0.80 if _EXPLICIT_SEQ_RE.search(str(t or "")) else 1.0
                for t in self.df["title"]
            ], dtype=np.float32)
            final_scores = final_scores * seq_penalty

        if ref_idx is not None:
            final_scores[ref_idx] = -1.0

        ranked_indices = np.argsort(final_scores)[::-1]
        target_count = (page + 1) * page_size + 12
        scan_limit = 2500

        seen_franchises: Set[str] = set(ref_franchise_keys)
        all_results: List[dict] = []

        for rank, raw_idx in enumerate(ranked_indices):
            if len(all_results) >= target_count or rank >= scan_limit:
                break
            idx = int(raw_idx)
            if final_scores[idx] <= 0.0 or fmt_mult[idx] <= 0.0:
                continue

            canon_idx = self._canonicalize_index(idx)
            if fmt_mult[canon_idx] <= 0.0:
                canon_idx = idx

            fk = self.franchise_keys[canon_idx]
            if fk and fk in seen_franchises:
                continue
            raw_fk = self.franchise_keys[idx]
            if raw_fk and raw_fk in seen_franchises:
                continue

            t_eng_c = str(self.df.at[canon_idx, "title_english"] or "").strip()
            ek_c = self._base_title(t_eng_c) if t_eng_c and t_eng_c.lower() != "nan" else ""
            if ek_c and ek_c in seen_franchises:
                continue

            row = self.df.iloc[canon_idx]
            item_score = float(row.get("score", 0.0) or 0.0)
            if item_score < 6.0 and strictness != "low":
                continue

            if fk:
                seen_franchises.add(fk)
            if raw_fk:
                seen_franchises.add(raw_fk)
            if ek_c:
                seen_franchises.add(ek_c)

            synopsis_raw = str(row.get("synopsis") or "No synopsis available.").strip()
            synopsis = synopsis_raw[:500] + "..." if len(synopsis_raw) > 500 else synopsis_raw

            mal_id_raw = row.get("mal_id")
            mal_id_val = None
            url = None
            if mal_id_raw is not None and not (isinstance(mal_id_raw, float) and pd.isna(mal_id_raw)):
                try:
                    mal_id_val = int(float(mal_id_raw))
                    url_section = "manga" if media_type == "manga" else "anime"
                    url = f"https://myanimelist.net/{url_section}/{mal_id_val}"
                except (ValueError, TypeError):
                    pass

            title_eng_raw = str(row.get("title_english") or "").strip()
            title_eng = title_eng_raw if title_eng_raw and title_eng_raw.lower() != "nan" else None

            yr_val = self.years[canon_idx] if self.years[canon_idx] < 9999 else None

            all_results.append({
                "title": str(row.get("title", "Unknown")),
                "title_english": title_eng,
                "image": str(row.get("image", "")),
                "synopsis": synopsis,
                "score": round(item_score, 2),
                "genres": list(row.get("clean_tag_list") or []),
                "similarity_score": round(float(final_scores[idx]), 4),
                "match_reason": self._build_match_reason(
                    float(raw_sem[idx]),
                    float(s_tag[idx]),
                    strategy,
                    has_valid_ref,
                    str(row.get("type") or ""),
                ),
                "url": url,
                "mal_id": mal_id_val,
                "format": str(row.get("type") or "") or None,
                "year": yr_val,
            })

        start = page * page_size
        end = start + page_size
        return all_results[start:end]

    @staticmethod
    def _build_match_reason(
        semantic: float,
        tag_sim: float,
        strategy: str,
        has_valid_ref: bool,
        fmt: str,
    ) -> str:
        if strategy == "popular_fallback":
            return f"Popular highly-rated {fmt or 'pick'}"
        parts = []
        if semantic > 0.50:
            parts.append(f"Strong thematic match ({semantic:.0%})")
        elif semantic > 0.35:
            parts.append(f"Moderate thematic match ({semantic:.0%})")
        elif semantic > 0.20:
            parts.append(f"Slight thematic match ({semantic:.0%})")

        if tag_sim > 0.45:
            parts.append(f"High genre overlap ({tag_sim:.0%})")
        elif tag_sim > 0.20:
            parts.append(f"Good genre overlap ({tag_sim:.0%})")

        if has_valid_ref:
            parts.append("Similar to reference title")

        return ". ".join(parts) if parts else f"Recommended {fmt or 'match'}"
