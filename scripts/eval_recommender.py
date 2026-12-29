"""
eval_recommender.py — Repeatable offline benchmark for Zesty's recommendation engine.

Evaluates reference matching, MAL-consensus overlap (Hit@10 / Recall@10),
core-tag precision@10, sequel/special/music leakage, and query latency.

Usage:
    ./.venv/bin/python scripts/eval_recommender.py
    ./.venv/bin/python scripts/eval_recommender.py --save baseline.json
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.agent.graph import run_agent

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Benchmark cases with MAL/community consensus titles (romaji + english variants)
BENCHMARK_CASES: List[Dict] = [
    {
        "query": "dark psychological anime like Death Note",
        "type": "anime",
        "core_tags": ["psychological"],
        "consensus": [
            ["code geass"],
            ["monster"],
            ["psycho-pass"],
            ["yakusoku no neverland", "promised neverland"],
            ["zankyou no terror", "terror in resonance"],
            ["boku dake ga inai machi", "erased"],
            ["youkoso jitsuryoku", "classroom of the elite"],
            ["death parade"],
            ["kiseijuu", "parasyte"],
            ["shinsekai yori", "from the new world"],
            ["id:invaded"],
        ],
    },
    {
        "query": "action anime like Attack on Titan",
        "type": "anime",
        "core_tags": ["action"],
        "consensus": [
            ["koutetsujou no kabaneri", "kabaneri"],
            ["86", "eighty-six", "eighty six"],
            ["fullmetal alchemist: brotherhood", "fullmetal alchemist"],
            ["code geass"],
            ["vinland saga"],
            ["neon genesis evangelion", "evangelion"],
            ["kiseijuu", "parasyte"],
            ["tokyo ghoul"],
            ["owari no seraph", "seraph of the end"],
            ["claymore"],
            ["jujutsu kaisen"],
            ["kimetsu no yaiba", "demon slayer"],
        ],
    },
    {
        "query": "sci-fi time travel anime like Steins;Gate",
        "type": "anime",
        "core_tags": ["sci-fi", "time travel"],
        "consensus": [
            ["boku dake ga inai machi", "erased"],
            ["re:zero"],
            ["summer time rendering", "summertime render"],
            ["madoka magica", "mahou shoujo madoka"],
            ["shiguang dailiren", "link click"],
            ["toki o kakeru shoujo", "girl who leapt through time"],
            ["tokyo revengers"],
            ["psycho-pass"],
            ["chaos;head", "chaos;child", "robotics;notes"],
            ["higashi no eden", "eden of the east"],
            ["orange"],
            ["vivy"],
        ],
    },
    {
        "query": "sad anime like Your Lie in April",
        "type": "anime",
        "core_tags": ["drama"],
        "consensus": [
            ["ano hi mita hana", "anohana"],
            ["clannad"],
            ["plastic memories"],
            ["violet evergarden"],
            ["koe no katachi", "a silent voice"],
            ["kimi no suizou", "want to eat your pancreas"],
            ["angel beats"],
            ["sangatsu no lion", "march comes in like a lion"],
            ["orange"],
            ["kimi no na wa", "your name"],
            ["nodame cantabile"],
        ],
    },
    {
        "query": "cozy slice of life comedy anime",
        "type": "anime",
        "core_tags": ["slice of life", "comedy"],
        "consensus": [
            ["yuru camp", "laid-back camp"],
            ["non non biyori"],
            ["barakamon"],
            ["nichijou"],
            ["k-on!"],
            ["danshi koukousei no nichijou", "daily lives of high school boys"],
            ["gakuen babysitters", "school babysitters"],
            ["tanaka-kun"],
            ["yotsuba"],
            ["spy x family"],
            ["bocchi the rock"],
            ["kimi to boku"],
            ["working!!"],
            ["azumanga daioh"],
            ["flying witch"],
        ],
    },
    {
        "query": "dark fantasy manga like Berserk",
        "type": "manga",
        "core_tags": ["fantasy"],
        "consensus": [
            ["claymore"],
            ["vinland saga"],
            ["vagabond"],
            ["mugen no juunin", "blade of the immortal"],
            ["kingdom"],
            ["ubel blatt", "übel blatt"],
            ["hellsing"],
            ["dorohedoro"],
            ["blame!"],
            ["shin angyo onshi"],
            ["gantz"],
            ["devilman"],
        ],
    },
    {
        "query": "romance manga like Fruits Basket",
        "type": "manga",
        "core_tags": ["romance"],
        "consensus": [
            ["kamisama hajimemashita", "kamisama kiss"],
            ["ouran koukou host club", "ouran high school host club"],
            ["kaichou wa maid-sama", "maid-sama"],
            ["kimi ni todoke"],
            ["ao haru ride", "blue spring ride"],
            ["akatsuki no yona", "yona of the dawn"],
            ["skip beat"],
            ["horimiya"],
            ["kareshi kanojo no jijou", "kare kano"],
            ["gakuen alice"],
            ["akagami no shirayuki-hime", "snow white with the red hair"],
            ["orange"],
            ["nana"],
        ],
    },
    {
        "query": "dark psychological anime like Frieren",
        "type": "anime",
        "core_tags": ["psychological"],
        "consensus": [],  # missing reference — test notice + tag fallback
        "expect_missing_ref": True,
    },
    {
        "query": "anime like Frieren",
        "type": "anime",
        "core_tags": [],
        "consensus": [],  # missing reference, 0 tags — test notice + popular picks (no music videos)
        "expect_missing_ref": True,
    },
]

_NON_MAIN_ANIME_TYPES = {"music", "special", "ova"}
_SEQUEL_LIKE_RE = re.compile(
    r"(\b\d+(?:st|nd|rd|th)\s+season\b|\bseason\s*[2-9]\b|\bfinal\s+season\b|"
    r"\bkanketsu-hen\b|\bspecial(?:s|\s+\d+)?\b|\bova\b|\bpart\s*[2-9]\b|"
    r"\brecap\b|◆|book of murder|sennen kessen-hen|heart of gold|"
    r"\bmovie\s*[2-9]\b|\bchapter\s*[2-9]\b)",
    re.I,
)


def _load_type_map(media_type: str) -> Dict[str, str]:
    p = DATA_DIR / f"refined_{media_type}_dataset.json"
    with open(p, encoding="utf-8") as f:
        rows = json.load(f)
    return {str(r.get("title", "")).lower(): str(r.get("type", "") or "").lower() for r in rows}


def _clean_tag_str(t: str) -> str:
    return re.sub(r"[\[\]'\"\\]", "", str(t)).strip().lower()


def _load_tag_map(media_type: str) -> Dict[str, Set[str]]:
    p = DATA_DIR / f"refined_{media_type}_dataset.json"
    with open(p, encoding="utf-8") as f:
        rows = json.load(f)
    out = {}
    for r in rows:
        title = str(r.get("title", "")).lower()
        raw = list(r.get("tags", []) or []) + list(r.get("genres", []) or [])
        out[title] = {_clean_tag_str(t) for t in raw if _clean_tag_str(t)}
    return out


def _matches_consensus(title: str, group: List[str]) -> bool:
    tl = title.lower()
    return any(alias in tl for alias in group)


def evaluate() -> Dict:
    anime_types = _load_type_map("anime")
    manga_types = _load_type_map("manga")
    anime_tags = _load_tag_map("anime")
    manga_tags = _load_tag_map("manga")

    total_hits = 0
    total_consensus_cases = 0
    total_music = 0
    total_special_ova = 0
    total_sequel_like = 0
    total_results = 0
    tag_precisions = []
    latencies = []
    case_reports = []

    for case in BENCHMARK_CASES:
        q = case["query"]
        mtype = case["type"]
        tmap = anime_types if mtype == "anime" else manga_types
        tgmap = anime_tags if mtype == "anime" else manga_tags

        t0 = time.time()
        out = run_agent(q, page=0)
        dt = time.time() - t0
        latencies.append(dt)

        results = out.get("results", [])
        titles = [r["title"] for r in results]
        notice = out.get("notice")

        hits = []
        if case["consensus"]:
            matched_groups = set()
            for t in titles:
                for gi, grp in enumerate(case["consensus"]):
                    if gi not in matched_groups and _matches_consensus(t, grp):
                        matched_groups.add(gi)
                        hits.append(t)
                        break
            total_hits += len(hits)
            total_consensus_cases += 1

        music_cnt = 0
        sp_ova_cnt = 0
        seq_cnt = 0
        for t in titles:
            ft = tmap.get(t.lower(), "")
            if mtype == "anime":
                if ft == "music":
                    music_cnt += 1
                elif ft in ("special", "ova"):
                    sp_ova_cnt += 1
            if _SEQUEL_LIKE_RE.search(t):
                seq_cnt += 1
        total_music += music_cnt
        total_special_ova += sp_ova_cnt
        total_sequel_like += seq_cnt
        total_results += len(titles)

        tag_prec = None
        if case["core_tags"] and titles:
            ok = sum(
                1 for t in titles
                if all(ct in tgmap.get(t.lower(), set()) for ct in case["core_tags"])
            )
            tag_prec = ok / len(titles)
            tag_precisions.append(tag_prec)

        rep = {
            "query": q,
            "latency_s": round(dt, 3),
            "count": len(titles),
            "consensus_hits": len(hits),
            "hit_titles": hits,
            "tag_precision": round(tag_prec, 2) if tag_prec is not None else None,
            "music": music_cnt,
            "special_ova": sp_ova_cnt,
            "sequel_like": seq_cnt,
            "notice": notice,
            "top5": titles[:5],
        }
        case_reports.append(rep)

        print(f"\nQuery: {q!r} ({dt:.2f}s)")
        if notice:
            print(f"  Notice: {notice}")
        print(f"  Top 5: {titles[:5]}")
        extra = []
        if case["consensus"]:
            extra.append(f"MAL hits@10={len(hits)}/{len(case['consensus'])} {hits}")
        if tag_prec is not None:
            extra.append(f"core_tag_prec={tag_prec:.0%}")
        extra.append(f"music={music_cnt} sp/ova={sp_ova_cnt} seq_like={seq_cnt}")
        print("  " + " | ".join(extra))

    summary = {
        "avg_consensus_hits_at_10": round(total_hits / max(total_consensus_cases, 1), 2),
        "total_consensus_hits": total_hits,
        "avg_core_tag_precision": round(sum(tag_precisions) / max(len(tag_precisions), 1), 3),
        "music_leakage": total_music,
        "special_ova_leakage": total_special_ova,
        "sequel_like_leakage": total_sequel_like,
        "total_results": total_results,
        "avg_latency_s": round(sum(latencies) / max(len(latencies), 1), 3),
        "cases": case_reports,
    }
    print("\n" + "=" * 70)
    print(
        f"SUMMARY | avg_MAL_hits@10={summary['avg_consensus_hits_at_10']} "
        f"(total {total_hits}) | avg_core_tag_prec={summary['avg_core_tag_precision']:.0%} | "
        f"music={total_music} | special/ova={total_special_ova} | "
        f"sequel_like={total_sequel_like} | avg_lat={summary['avg_latency_s']:.2f}s"
    )
    print("=" * 70)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", help="Save JSON report to path")
    args = ap.parse_args()
    res = evaluate()
    if args.save:
        Path(args.save).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved report to {args.save}")
