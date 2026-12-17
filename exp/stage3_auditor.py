#!/usr/bin/env python3
"""
Stage 3: Local LLM Evidence Auditor & Rubric Grader (Ollama + llama3.2:3b / qwen2.5:1.5b).

Reads Stage 2 reranked output (`stage2_details.json`), Stage 1 entry texts
(`exp_output_details.json`), Stage 0 filtered resumes (`parsed_resumes_filtered.json`),
and reuses `load_spec` from `stage1_scorer.py`.

Memory behavior:
- Keeps the Ollama model loaded during the batch (`keep_alive="5m"`) so it loads once.
- Passes `keep_alive=0` on the final candidate (including on fallback) so Ollama frees RAM on exit.
"""

import argparse
import gc
import itertools
import json
import os
import re
from typing import Literal

from ollama import Client
from pydantic import BaseModel, Field, field_validator

from .stage1_scorer import load_spec

# ----------------------------- DEFAULT PATHS -----------------------------

DEFAULT_STAGE2_DETAILS = r"D:\resume_project\stage2_details.json"
DEFAULT_STAGE1_DETAILS = r"D:\resume_project\exp_output_details.json"
DEFAULT_FILTERED_RESUMES = r"D:\resume_project\parsed_resumes_filtered.json"
DEFAULT_SPEC = r"D:\resume_project\JD.json"
DEFAULT_STAGE3_OUT = r"D:\resume_project\final_shortlist_scores.json"
DEFAULT_STAGE3_DETAILS = r"D:\resume_project\final_shortlist_details.json"

DEFAULT_OLLAMA_MODEL = "llama3.2:3b"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"

# ----------------------------- STAGE 3 CONFIG -----------------------------

TOP_N_FOR_AUDIT = 35
STAGE2_FINAL_WEIGHT = 0.60
LLM_FINAL_WEIGHT = 0.40
MAX_RESUME_CHARS = 1500  # Top 3 entries + skills (~380 tokens) -> fast CPU prefill


# ----------------------------- PYDANTIC SCHEMA -----------------------------


class CandidateAudit(BaseModel):
    ownership_and_depth: int = Field(..., ge=1, le=5)
    impact_and_metrics: int = Field(..., ge=1, le=5)
    stack_credibility: int = Field(..., ge=1, le=5)
    experience_tier_assessment: Literal[
        "strong_industrial",
        "solid_adjacent_engineer",
        "promising_junior_or_intern",
        "project_only_or_shallow",
    ] = "project_only_or_shallow"
    strengths: list[str] = Field(default_factory=list)
    red_flags_or_gaps: list[str] = Field(default_factory=list)
    interview_questions: list[str] = Field(default_factory=list)
    one_line_verdict: str = ""

    @field_validator(
        "ownership_and_depth", "impact_and_metrics", "stack_credibility", mode="before"
    )
    @classmethod
    def clamp_score(cls, v):
        try:
            return max(1, min(5, int(round(float(v)))))
        except (TypeError, ValueError):
            return 3

    @field_validator("experience_tier_assessment", mode="before")
    @classmethod
    def normalize_tier(cls, v):
        val = str(v).strip().lower()
        allowed = {
            "strong_industrial",
            "solid_adjacent_engineer",
            "promising_junior_or_intern",
            "project_only_or_shallow",
        }
        return val if val in allowed else "project_only_or_shallow"

    @field_validator(
        "strengths", "red_flags_or_gaps", "interview_questions", mode="before"
    )
    @classmethod
    def ensure_list(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            return [v] if v.strip() and v.strip().lower() != "none" else []
        return [str(x) for x in v if str(x).strip()]


# ----------------------------- HELPERS -----------------------------


def build_jd_summary(spec_path):
    spec = load_spec(spec_path)
    must_have = [g["name"] for g in spec.must]
    preferred = [g["name"] for g in spec.preferred]
    responsibilities = [r["text"] for r in spec.responsibilities]
    exp_str = f"{spec.min_years:g}-{spec.max_years:g} years"

    return (
        f"Role: {spec.role or 'Target Role'}\n"
        f"Target Experience: {exp_str}\n"
        f"Must-Have Skills: {', '.join(must_have)}\n"
        f"Preferred Skills: {', '.join(preferred)}\n"
        f"Key Responsibilities:\n- " + "\n- ".join(responsibilities)
    )


def load_skills_lookup(filtered_resumes_path):
    if not filtered_resumes_path or not os.path.exists(filtered_resumes_path):
        return {}
    with open(filtered_resumes_path, encoding="utf-8") as f:
        resumes = json.load(f)
    if isinstance(resumes, dict):
        resumes = [resumes]
    return {
        r.get("filename", "unknown"): (r.get("sections") or {}).get("SKILLS", "")
        for r in resumes
    }


def sanitize_text(text: str) -> str:
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text or "")


def format_candidate_dossier(filename, stage2_info, stage1_info, skills_text):
    years = stage2_info.get("years_experience", 0)
    stage2_score = stage2_info.get("stage2_score", 0)

    s2_scores_by_title = {
        e["title"]: e["score"] for e in stage2_info.get("entry_rerank_details", [])
    }

    entries_summary = []
    evidence_blocks = []

    for entry in (stage1_info or {}).get("individual_entries", [])[:3]:
        title = sanitize_text(entry["title"])
        kind = entry["type"].upper()
        rel_score = s2_scores_by_title.get(entry["title"], entry["score"])
        entries_summary.append(f"- [{kind}] {title} (Relevance: {rel_score}/100)")
        evidence_blocks.append(f"[{kind}] {title}\n{sanitize_text(entry['text'])}")

    if skills_text:
        evidence_blocks.append(f"SKILLS:\n{sanitize_text(skills_text)}")

    evidence_text = "\n\n".join(evidence_blocks)[:MAX_RESUME_CHARS].strip()

    return (
        f"Candidate: {filename} | Tenure: {years} yrs | Stage 2 Score: {stage2_score}/100\n"
        f"Entries:\n" + "\n".join(entries_summary) + "\n\n"
        f"--- EVIDENCE ---\n{evidence_text}"
    )


def compute_rubric_score(
    audit: CandidateAudit, years_experience: float = 0.0, has_work_entry: bool = False
) -> tuple[float, str]:
    raw_avg = (
        0.40 * audit.ownership_and_depth
        + 0.30 * audit.impact_and_metrics
        + 0.30 * audit.stack_credibility
    )
    base_100 = ((raw_avg - 1.0) / 4.0) * 100.0

    # Prevent small models from misclassifying experienced engineers as project-only
    tier = audit.experience_tier_assessment
    if tier == "project_only_or_shallow" and (
        years_experience >= 1.0 or has_work_entry
    ):
        tier = "strong_industrial"

    tier_adjustments = {
        "strong_industrial": 5.0,
        "solid_adjacent_engineer": 2.0,
        "promising_junior_or_intern": -3.0,
        "project_only_or_shallow": -8.0,
    }
    adjusted = base_100 + tier_adjustments.get(tier, 0.0)
    return max(0.0, min(100.0, adjusted)), tier


def audit_candidate(
    client: Client,
    model_name: str,
    jd_summary: str,
    dossier: str,
    unload_after: bool = False,
) -> CandidateAudit:
    system_prompt = (
        "You are a technical recruiter grading a candidate against a Job Description on a 1 to 5 scale "
        "(1 = missing/trivial, 2 = basic, 3 = solid/competent, 4 = strong/production-grade, 5 = exceptional/architected). "
        "Base scores ONLY on evidence in the dossier. Keep arrays to max 2 short strings. "
        "If Tenure > 0 years or an [EXPERIENCE] entry is present, do NOT classify as project_only_or_shallow. "
        "Return ONLY valid JSON with these exact keys:\n"
        '{"ownership_and_depth": <int 1-5>, "impact_and_metrics": <int 1-5>, "stack_credibility": <int 1-5>, '
        '"experience_tier_assessment": "<strong_industrial|solid_adjacent_engineer|promising_junior_or_intern|project_only_or_shallow>", '
        '"strengths": ["..."], "red_flags_or_gaps": ["..."], '
        '"interview_questions": ["..."], "one_line_verdict": "..."}'
    )

    user_prompt = (
        f"=== JOB DESCRIPTION ===\n{jd_summary}\n\n"
        f"=== CANDIDATE DOSSIER ===\n{dossier}\n\n"
        "Respond with valid JSON only."
    )

    response = client.chat(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        format="json",
        keep_alive=0 if unload_after else "5m",
        options={
            "temperature": 0.0,
            "num_ctx": 2048,
            "num_predict": 320,
        },
    )

    return CandidateAudit.model_validate_json(response.message.content)


# ----------------------------- MAIN -----------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Stage 3 Local Ollama LLM Evidence Auditor"
    )
    parser.add_argument("--stage2", default=DEFAULT_STAGE2_DETAILS)
    parser.add_argument("--stage1", default=DEFAULT_STAGE1_DETAILS)
    parser.add_argument("--resumes", default=DEFAULT_FILTERED_RESUMES)
    parser.add_argument("--spec", default=DEFAULT_SPEC)
    parser.add_argument("--out", default=DEFAULT_STAGE3_OUT)
    parser.add_argument("--details", default=DEFAULT_STAGE3_DETAILS)
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--host", default=DEFAULT_OLLAMA_HOST)
    parser.add_argument("--top-n", type=int, default=TOP_N_FOR_AUDIT)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    with open(args.stage2, encoding="utf-8") as f:
        stage2_payload = json.load(f)
    with open(args.stage1, encoding="utf-8") as f:
        stage1_data = json.load(f)

    reranked = stage2_payload.get("reranked", stage2_payload)
    top_stage2 = list(itertools.islice(reranked.items(), args.top_n))

    if not top_stage2:
        print("No candidates found in Stage 2 output.")
        return

    jd_summary = build_jd_summary(args.spec)
    skills_lookup = load_skills_lookup(args.resumes)
    client = Client(host=args.host, timeout=args.timeout)

    total = len(top_stage2)
    print(f"Auditing top {total} candidates locally using Ollama ({args.model})...\n")

    final_results = {}

    for idx, (filename, s2_info) in enumerate(top_stage2, start=1):
        is_last = idx == total
        print(f"[{idx}/{total}] Auditing: {filename} ...", end=" ", flush=True)

        stage1_info = stage1_data.get(filename) or {}
        years_exp = float(s2_info.get("years_experience") or 0.0)
        has_work_entry = any(
            e.get("type") == "experience"
            for e in stage1_info.get("individual_entries", [])
        )

        dossier = format_candidate_dossier(
            filename,
            s2_info,
            stage1_info,
            skills_lookup.get(filename, ""),
        )

        try:
            audit = audit_candidate(
                client, args.model, jd_summary, dossier, unload_after=is_last
            )
            llm_score, effective_tier = compute_rubric_score(
                audit, years_experience=years_exp, has_work_entry=has_work_entry
            )
            audit.experience_tier_assessment = effective_tier

            s2_exact = float(
                s2_info.get("stage2_exact", s2_info.get("stage2_score", 0))
            )
            final_score = STAGE2_FINAL_WEIGHT * s2_exact + LLM_FINAL_WEIGHT * llm_score

            print(
                f"Done -> Final: {round(final_score)}/100 "
                f"(S2: {round(s2_exact)}, LLM: {round(llm_score)}, Tier: {effective_tier})"
            )

            final_results[filename] = {
                "final_score": int(round(final_score)),
                "final_exact": round(final_score, 2),
                "stage2_score": s2_info.get("stage2_score"),
                "stage1_score": s2_info.get("stage1_score"),
                "llm_rubric_score": round(llm_score, 2),
                "years_experience": s2_info.get("years_experience"),
                "llm_audit": audit.model_dump(),
            }

        except Exception as exc:
            print(f"Failed ({exc}) -> Falling back to Stage 2 score")
            if is_last:
                try:
                    client.generate(model=args.model, prompt="", keep_alive=0)
                except Exception:
                    pass
            s2_exact = float(
                s2_info.get("stage2_exact", s2_info.get("stage2_score", 0))
            )
            final_results[filename] = {
                "final_score": int(round(s2_exact)),
                "final_exact": round(s2_exact, 2),
                "stage2_score": s2_info.get("stage2_score"),
                "stage1_score": s2_info.get("stage1_score"),
                "llm_rubric_score": None,
                "years_experience": s2_info.get("years_experience"),
                "llm_error": str(exc),
            }

    # Free loaded dicts before writing output
    del stage2_payload, stage1_data, skills_lookup
    gc.collect()

    ordered_final = sorted(
        final_results.items(), key=lambda item: item[1]["final_exact"], reverse=True
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                fname: {
                    "final_score": res["final_score"],
                    "stage2_score": res["stage2_score"],
                    "llm_score": res["llm_rubric_score"],
                    "verdict": res.get("llm_audit", {}).get("one_line_verdict", ""),
                }
                for fname, res in ordered_final
            },
            f,
            indent=4,
            ensure_ascii=False,
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.details)), exist_ok=True)
    with open(args.details, "w", encoding="utf-8") as f:
        json.dump(dict(ordered_final), f, indent=4, ensure_ascii=False)

    print("\nFinal Shortlist Ranking (Stage 1 + Stage 2 + Local LLM Audit)")
    print("-" * 80)
    print(f"{'Rank':<5} {'Final':<8} {'Stage 2':<9} {'LLM':<7} {'Candidate'}")
    print("-" * 80)
    for rank, (fname, res) in enumerate(ordered_final, start=1):
        llm_disp = (
            f"{int(round(res['llm_rubric_score']))}"
            if res["llm_rubric_score"] is not None
            else "ERR"
        )
        print(
            f"{rank:>3}.  {res['final_score']:>3}/100  {res['stage2_score']:>3}/100   {llm_disp:>3}     {fname}"
        )

    print("\nSaved final shortlist:", args.out)
    print("Saved detailed audit report:", args.details)


if __name__ == "__main__":
    main()
