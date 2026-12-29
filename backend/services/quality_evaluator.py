"""
quality_evaluator.py — Quality metric computation for the evaluator node.

Evaluates against core query tags (not noisy expanded tags) and preserves
multi-word tags like "slice of life" and "time travel".
"""

from typing import List, Dict


def evaluate_results(
    results: List[dict],
    tags: List[str],
    refinement_count: int,
) -> Dict:
    result_count = len(results)

    all_genres_lower: set = set()
    for result in results:
        for genre in result.get("genres", []):
            if isinstance(genre, str) and genre.strip():
                all_genres_lower.add(genre.strip().lower())

    clean_tags = [t.strip() for t in (tags or []) if isinstance(t, str) and t.strip()]

    if not clean_tags:
        coverage = 1.0 if result_count >= 3 else 0.0
        uncovered_tags: List[str] = []
    else:
        covered = [t for t in clean_tags if t.lower() in all_genres_lower]
        uncovered_tags = [t for t in clean_tags if t.lower() not in all_genres_lower]
        coverage = len(covered) / len(clean_tags)

    diversity = len(all_genres_lower)

    if not results:
        avg_score = 0.0
    else:
        scores = [float(result.get("score", 0.0)) for result in results]
        avg_score = sum(scores) / len(scores)

    if (
        result_count < 3
        or (clean_tags and coverage < 0.4 and refinement_count < 2)
        or (avg_score < 6.0 and refinement_count < 2)
    ):
        verdict = "needs_refinement"
    else:
        verdict = "quality_ok"

    return {
        "coverage": coverage,
        "diversity": diversity,
        "avg_score": avg_score,
        "result_count": result_count,
        "verdict": verdict,
        "uncovered_tags": uncovered_tags,
    }
