#!/usr/bin/env python3
"""
Stage 2: Cross-Encoder Semantic Reranker for Resume Screening.

Reads Stage 1 detailed output (`exp_output_details.json`), slices the top shortlist
pool (already pre-filtered by Stage 0 and sorted by Stage 1), and reranks them
using a local Cross-Encoder (`models/bge-reranker-base`).

Requires:
  pip install sentence-transformers torch
"""

import argparse
import json
import math
import os
from config import *

from .stage1_scorer import (
    REAL_WORLD_EXPERIENCE_FACTOR,
    RESPONSIBILITY_LINE_WEIGHT,
    RESPONSIBILITY_WHOLE_WEIGHT,
    TOP_K_RESPONSIBILITIES,
    aggregate_entry_scores,
)

# ----------------------------- DEFAULT PATHS -----------------------------

DEFAULT_STAGE1_DETAILS = EXP_OUTPUT_DETAILS
DEFAULT_SPEC = JD_JSON
DEFAULT_STAGE2_OUT = r"D:\resume_project\stage2_scores.json"
DEFAULT_STAGE2_DETAILS = r"D:\resume_project\stage2_details.json"
DEFAULT_CROSS_MODEL = MODEL_PATH_BGE

# ----------------------------- STAGE 2 CONFIG -----------------------------

TOP_N_POOL = 150  # Maximum candidates to pass into Stage 2
SCORE_MARGIN = 22.0  # Also include anyone within this margin of the #1 Stage 1 score
MAX_ENTRIES_PER_CAND = 4  # Top-N entries from Stage 1 to evaluate per candidate

# Blend between Stage 1 (bi-encoder + rules + tenure) and Stage 2 (cross-encoder)
STAGE1_BLEND_WEIGHT = 0.45
STAGE2_BLEND_WEIGHT = 0.55

# Blend between Cross-Encoder semantic score and Stage 1 entry score
CE_ENTRY_WEIGHT = 0.70
S1_ENTRY_WEIGHT = 0.30


# ----------------------------- HELPERS -----------------------------


def sigmoid(logit):
    """Convert raw Cross-Encoder logit into a smooth 0..1 probability score."""
    logit = max(-20.0, min(20.0, float(logit)))
    return 1.0 / (1.0 + math.exp(-logit))


def extract_queries(stage1_data, spec_path):
    """
    Reuse responsibility lines and weights already parsed by Stage 1 from
    exp_output_details.json; read only the role title from JD.json if available.
    """
    role = ""
    if spec_path and os.path.exists(spec_path):
        with open(spec_path, encoding="utf-8") as f:
            role = str(json.load(f).get("role", "")).strip()

    raw_lines = []
    for info in stage1_data.values():
        for entry in info.get("individual_entries", []):
            matches = entry.get("responsibility_matches")
            if matches:
                raw_lines = [
                    {"raw_text": m["responsibility"], "weight": m["weight"]}
                    for m in matches
                ]
                break
        if raw_lines:
            break

    lines = [
        {
            "raw_text": item["raw_text"],
            "query": (
                f"Role: {role}. Responsibility: {item['raw_text']}"
                if role
                else item["raw_text"]
            ),
            "weight": item["weight"],
        }
        for item in raw_lines
    ]

    full_block = " ".join(item["raw_text"] for item in lines)
    if role and full_block:
        full_block = f"Role: {role}. Key Responsibilities: {full_block}"

    return lines, full_block


def select_stage2_pool(stage1_data, top_n, margin):
    """
    exp_output_details.json is already pre-filtered by Stage 0 and sorted
    descending by Stage 1 score. Slice top_n or candidates within `margin` of #1.
    """
    items = [
        (fname, info)
        for fname, info in stage1_data.items()
        if info.get("individual_entries")
    ]
    if not items:
        return [], {}

    top_score = items[0][1]["score"]
    floor_score = top_score - margin

    selected, dropped = [], {}
    for idx, (fname, info) in enumerate(items):
        if idx < top_n or info["score"] >= floor_score:
            selected.append((fname, info))
        else:
            dropped[fname] = {
                "stage1_score": info["score"],
                "reason": f"Below Stage 2 cutoff (rank {idx + 1}, score {info['score']} < {floor_score:.1f})",
            }

    return selected, dropped


def load_cross_encoder(model_name):
    from sentence_transformers import CrossEncoder

    print(f"Loading local Cross-Encoder: {model_name}")
    return CrossEncoder(
        model_name,
        max_length=512,
        local_files_only=os.path.exists(model_name),
    )


# ----------------------------- MAIN RERANKING -----------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Stage 2 Cross-Encoder Semantic Reranker"
    )
    parser.add_argument(
        "--stage1",
        default=DEFAULT_STAGE1_DETAILS,
        help="Path to Stage 1 exp_output_details.json",
    )
    parser.add_argument(
        "--spec", default=DEFAULT_SPEC, help="Path to JD.json (for role title)"
    )
    parser.add_argument(
        "--out", default=DEFAULT_STAGE2_OUT, help="Compact Stage 2 ranking JSON"
    )
    parser.add_argument(
        "--details",
        default=DEFAULT_STAGE2_DETAILS,
        help="Detailed Stage 2 reranking report JSON",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_CROSS_MODEL,
        help="Local path or HuggingFace CrossEncoder model name",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=TOP_N_POOL,
        help="Max candidates to rerank from Stage 1",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=SCORE_MARGIN,
        help="Point margin below #1 Stage 1 score to also include",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Cross-Encoder inference batch size"
    )
    args = parser.parse_args()

    with open(args.stage1, encoding="utf-8") as f:
        stage1_data = json.load(f)

    resp_lines, full_resp_block = extract_queries(stage1_data, args.spec)
    if not resp_lines:
        raise ValueError("No responsibilities found in Stage 1 output for Stage 2.")

    pool, dropped = select_stage2_pool(stage1_data, args.top_n, args.margin)
    print(
        f"Stage 1 survivors: {len(stage1_data)} | Selected for Stage 2: {len(pool)} | Cutoff dropped: {len(dropped)}"
    )

    if not pool:
        print("No eligible candidates to rerank.")
        return

    model = load_cross_encoder(args.model)

    # Single batched forward pass across all pooled (JD, entry) pairs
    pairs, pair_map = [], []
    for cand_idx, (_, info) in enumerate(pool):
        for entry_idx, entry in enumerate(
            info["individual_entries"][:MAX_ENTRIES_PER_CAND]
        ):
            passage = f"{entry['title']} ({entry['type']}): {entry['text']}"
            for line_idx, line in enumerate(resp_lines):
                pairs.append((line["query"], passage))
                pair_map.append((cand_idx, entry_idx, "line", line_idx))
            if full_resp_block:
                pairs.append((full_resp_block, passage))
                pair_map.append((cand_idx, entry_idx, "whole", -1))

    print(f"Scoring {len(pairs)} (JD, resume_entry) pairs with Cross-Encoder...")
    raw_logits = model.predict(
        pairs, batch_size=args.batch_size, show_progress_bar=True
    )

    structured = {
        cand_idx: {
            entry_idx: {"lines": [], "whole": None}
            for entry_idx in range(
                len(pool[cand_idx][1]["individual_entries"][:MAX_ENTRIES_PER_CAND])
            )
        }
        for cand_idx in range(len(pool))
    }

    for (cand_idx, entry_idx, q_type, line_idx), logit in zip(pair_map, raw_logits):
        prob = sigmoid(logit)
        if q_type == "line":
            structured[cand_idx][entry_idx]["lines"].append(
                {
                    "responsibility": resp_lines[line_idx]["raw_text"],
                    "logit": round(float(logit), 4),
                    "cross_score": round(prob * 100, 2),
                    "prob": prob,
                    "weight": resp_lines[line_idx]["weight"],
                }
            )
        else:
            structured[cand_idx][entry_idx]["whole"] = {
                "logit": round(float(logit), 4),
                "cross_score": round(prob * 100, 2),
                "prob": prob,
            }

    reranked_results = {}

    for cand_idx, (filename, info) in enumerate(pool):
        top_entries = info["individual_entries"][:MAX_ENTRIES_PER_CAND]
        entry_evaluations = []

        for entry_idx, entry in enumerate(top_entries):
            line_items = sorted(
                structured[cand_idx][entry_idx]["lines"],
                key=lambda x: x["prob"],
                reverse=True,
            )
            top_k_lines = line_items[:TOP_K_RESPONSIBILITIES]

            line_prob = (
                sum(x["prob"] * x["weight"] for x in top_k_lines)
                / sum(x["weight"] for x in top_k_lines)
                if top_k_lines
                else 0.0
            )
            whole_obj = structured[cand_idx][entry_idx]["whole"]
            whole_prob = whole_obj["prob"] if whole_obj else line_prob

            ce_entry_prob = (
                RESPONSIBILITY_LINE_WEIGHT * line_prob
                + RESPONSIBILITY_WHOLE_WEIGHT * whole_prob
            )
            combined_entry_prob = CE_ENTRY_WEIGHT * ce_entry_prob + S1_ENTRY_WEIGHT * (
                entry["score"] / 100.0
            )

            entry_evaluations.append(
                {
                    "title": entry["title"],
                    "type": entry["type"],
                    "score": round(combined_entry_prob * 100, 2),
                    "stage1_entry_score": entry["score"],
                    "cross_encoder_entry_score": round(ce_entry_prob * 100, 2),
                    "whole_block_cross_score": (
                        whole_obj["cross_score"] if whole_obj else None
                    ),
                    "top_cross_matches": [
                        {
                            "responsibility": m["responsibility"],
                            "cross_score": m["cross_score"],
                            "logit": m["logit"],
                        }
                        for m in top_k_lines
                    ],
                }
            )

        ce_agg = aggregate_entry_scores(entry_evaluations) or 0.0
        exp_factor = info.get(
            "real_world_experience_factor",
            REAL_WORLD_EXPERIENCE_FACTOR["project_only"],
        )
        ce_candidate_adjusted = (ce_agg * 100.0) * exp_factor

        stage1_score = float(info["score"])
        final_stage2_score = (
            STAGE1_BLEND_WEIGHT * stage1_score
            + STAGE2_BLEND_WEIGHT * ce_candidate_adjusted
        )

        reranked_results[filename] = {
            "stage2_score": int(round(final_stage2_score)),
            "stage2_exact": round(final_stage2_score, 2),
            "stage1_score": int(round(stage1_score)),
            "rank_delta_score": round(final_stage2_score - stage1_score, 2),
            "cross_encoder_score": round(ce_candidate_adjusted, 2),
            "years_experience": info.get("years_experience"),
            "real_world_experience_factor": exp_factor,
            "entry_rerank_details": sorted(
                entry_evaluations, key=lambda x: x["score"], reverse=True
            ),
        }

    ordered = sorted(
        reranked_results.items(), key=lambda item: item[1]["stage2_exact"], reverse=True
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                fname: {
                    "stage2_score": res["stage2_score"],
                    "stage1_score": res["stage1_score"],
                    "delta": res["rank_delta_score"],
                }
                for fname, res in ordered
            },
            f,
            indent=4,
            ensure_ascii=False,
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.details)), exist_ok=True)
    with open(args.details, "w", encoding="utf-8") as f:
        json.dump(
            {"reranked": dict(ordered), "filtered_out": dropped},
            f,
            indent=4,
            ensure_ascii=False,
        )

    print("\nStage 2 Reranked Candidate Shortlist")
    print("-" * 72)
    print(f"{'Rank':<5} {'Stage 2':<9} {'Stage 1':<9} {'Shift':<8} {'Candidate'}")
    print("-" * 72)
    for rank, (fname, res) in enumerate(ordered, start=1):
        delta_str = f"{res['rank_delta_score']:+.1f}"
        print(
            f"{rank:>3}.  {res['stage2_score']:>3}/100   {res['stage1_score']:>3}/100   {delta_str:>6}   {fname}"
        )

    print("\nSaved Stage 2 ranking:", args.out)
    print("Saved Stage 2 details:", args.details)


if __name__ == "__main__":
    main()
