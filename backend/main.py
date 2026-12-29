"""
main.py — FastAPI entry point for the AI recommendation agent.

Run with:
    cd project_root
    uvicorn backend.main:app --reload

The agent pipeline:
    POST /recommend  →  process → reasoning → recommend → evaluate → (refine →)* output
                                                 ↑
                                    loads anime_recommender.pkl
                                    or  manga_recommender.pkl
                                    (from data/ directory, once at startup)

The response includes:
  - results          : ranked recommendation items (with optional similarity_score / match_reason)
  - reasoning_trace  : list of human-readable strings explaining each decision made by the agent
  - refinement_count : number of quality-evaluation refinement cycles that occurred (0–2)
  - page             : the page number returned (0-indexed)
  - has_more         : whether more results are available on the next page
"""

import random
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Set

from backend.agent.graph import run_agent
from backend.agent.nodes.recommend import preload_models, _get_model


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Pre-load recommender models & SentenceTransformer once at startup."""
    try:
        preload_models()
    except Exception as exc:
        print(f"[startup] Warning: preload skipped ({exc})")
    yield


# ── App ────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Anime / Manga Recommendation Agent",
    description=(
        "LangGraph-powered agent that processes a user query through a dynamic "
        "pipeline: process → (simple|deep)_reasoning → recommend → evaluate → "
        "(refine →)* output. Returns ranked recommendations from a pre-trained "
        "ML model together with a reasoning trace and refinement count."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response schemas ─────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str
    page: int = 0   # 0-indexed page number for Load More

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"query": "dark anime like Attack on Titan", "page": 0},
                {"query": "romance manga like Fruits Basket", "page": 1},
            ]
        }
    }


class RecommendationItem(BaseModel):
    title:            str
    title_english:    Optional[str]   = None
    image:            str
    synopsis:         str
    score:            float
    genres:           List[str]
    similarity_score: Optional[float] = None
    match_reason:     Optional[str]   = None
    url:              Optional[str]   = None
    mal_id:           Optional[int]   = None
    format:           Optional[str]   = None
    year:             Optional[int]   = None


class RecommendationResponse(BaseModel):
    results:          List[RecommendationItem]
    reasoning_trace:  List[str]
    refinement_count: int
    page:             int
    has_more:         bool
    notice:           Optional[str] = None


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    """Root endpoint - Welcome message and API information."""
    return {
        "message": "🎌 Anime & Manga Recommendation API",
        "description": "LangGraph-powered recommendation system with AI agent pipeline",
        "version": "2.0.0",
        "endpoints": {
            "health": "/health",
            "docs": "/docs",
            "recommend": "POST /recommend"
        },
        "example_usage": {
            "endpoint": "POST /recommend",
            "body": {"query": "dark anime like Death Note"},
            "description": "Get personalized anime/manga recommendations"
        },
        "features": [
            "7-node AI agent pipeline",
            "26,000+ anime & manga database",
            "Reasoning trace explanations",
            "Automatic query refinement",
            "Content-based filtering",
            "Paginated Load More support",
        ]
    }


@app.post("/recommend", response_model=RecommendationResponse)
def get_recommendations(body: QueryRequest):
    """
    Run the full agent pipeline on a user query.

    Supports pagination via the `page` field (0-indexed). Page 0 runs the
    full agent pipeline; subsequent pages re-run with the page offset so
    the model returns the next batch of 10 deduplicated results.

    Request:
        { "query": "dark anime like Death Note", "page": 0 }

    Response:
        {
          "results": [...],           // 10 items for this page
          "reasoning_trace": [...],
          "refinement_count": 0,
          "page": 0,
          "has_more": true            // false when no more results exist
        }

    Errors:
        400 — empty query
        404 — model .pkl file not found at expected path
        500 — model failed to produce results
    """
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        output = run_agent(query=body.query, page=body.page)
        results = output.get("results", [])
        return RecommendationResponse(
            results=results,
            reasoning_trace=output.get("reasoning_trace", []),
            refinement_count=output.get("refinement_count", 0),
            page=body.page,
            has_more=len(results) == 24,  # full page of 24 → assume more exist
            notice=output.get("notice"),
        )

    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    except (ValueError, AttributeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/health")
def health_check():
    """Liveness probe — returns 200 if the service is up."""
    return {"status": "ok", "service": "recommendation-agent"}


def _sample_discover_pool(media_type: str) -> List[dict]:
    """Build a pool of popular, well-rated, canonical base entries for swiping."""
    model = _get_model(media_type)
    df = model.df
    allowed_formats = {"tv", "movie"} if media_type == "anime" else {"manga", "manhwa", "manhua"}
    min_score = 7.4 if media_type == "anime" else 7.5
    min_members = 25000 if media_type == "anime" else 8000

    items = []
    seen_fk = set()
    for idx in range(len(df)):
        fmt = model.formats[idx]
        if fmt not in allowed_formats:
            continue
        score = float(model.raw_scores[idx])
        members = float(model.members[idx])
        if score < min_score or members < min_members:
            continue
        canon_idx = model._canonicalize_index(idx)
        if canon_idx != idx:
            continue
        fk = model.franchise_keys[idx]
        if fk and fk in seen_fk:
            continue
        row = df.iloc[idx]
        img = str(row.get("image") or "").strip()
        if (
            not img
            or not img.startswith("https://cdn.myanimelist.net/images/")
            or "questionmark" in img.lower()
            or "apple-touch-icon" in img.lower()
        ):
            continue
        mal_id_raw = row.get("mal_id")
        if mal_id_raw is None:
            continue
        try:
            mal_id = int(float(mal_id_raw))
        except (ValueError, TypeError):
            continue
        if fk:
            seen_fk.add(fk)

        title_eng_raw = str(row.get("title_english") or "").strip()
        title_eng = title_eng_raw if title_eng_raw and title_eng_raw.lower() != "nan" else None
        yr = model.years[idx] if model.years[idx] < 9999 else None
        syn = str(row.get("synopsis") or "").strip()
        items.append({
            "key": f"{media_type}:{mal_id}",
            "mal_id": mal_id,
            "media_type": media_type,
            "title": str(row.get("title") or "Unknown"),
            "title_english": title_eng,
            "format": fmt,
            "year": yr,
            "score": round(score, 2),
            "genres": list(row.get("clean_tag_list") or [])[:4],
            "synopsis": (syn[:220] + "...") if len(syn) > 220 else syn,
            "image": img,
            "url": f"https://myanimelist.net/{media_type}/{mal_id}",
        })
    return items


@app.get("/discover")
def discover_cards(
    media_type: str = Query("all", pattern="^(all|anime|manga)$"),
    limit: int = Query(20, ge=1, le=50),
    exclude: str = Query("", description="Comma-separated keys like anime:1,manga:2"),
):
    """Return shuffled high-quality anime/manga cards for the endless swipe deck."""
    excluded: Set[str] = {k.strip() for k in exclude.split(",") if k.strip()}
    pool: List[dict] = []
    try:
        if media_type in ("all", "anime"):
            pool.extend(_sample_discover_pool("anime"))
        if media_type in ("all", "manga"):
            pool.extend(_sample_discover_pool("manga"))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    candidates = [item for item in pool if item["key"] not in excluded]
    # If the user has swiped through everything, wrap cleanly
    if len(candidates) < limit:
        candidates = pool
    random.shuffle(candidates)
    return {"cards": candidates[:limit], "total_pool": len(pool)}
