#!/usr/bin/env python3
"""
Stage 1: Evidence-based transformer resume scorer (runs on Stage 0 output).

Reads : parsed_resumes_filtered.json + JD.json
Writes: exp_output_scores.json + exp_output_details.json
"""

import argparse
import json
import os
import re
from datetime import date
from config import *
from .skill_matcher import (
    GENERIC_STEMS,
    content_stems,
    normalize,
    parse_skill_groups,
    skill_group_credit,
    term_pattern,
    weighted_skill_coverage,
)

# ----------------------------- DEFAULT PATHS -----------------------------

DEFAULT_INPUT = PARSED_RESUME_PATH_FILTERED
DEFAULT_OUTPUT = r"D:\resume_project\exp_output_scores.json"
DEFAULT_SPEC = JD_JSON
DEFAULT_DETAILS = r"D:\resume_project\exp_output_details.json"

DEFAULT_MODEL = MODEL_PATH_MINI
from sentence_transformers import SentenceTransformer

# ----------------------------- SCORE WEIGHTS -----------------------------

ENTRY_RESPONSIBILITY_WEIGHT = 0.72
ENTRY_TECH_WEIGHT = 0.28

RESPONSIBILITY_LINE_WEIGHT = 0.65
RESPONSIBILITY_WHOLE_WEIGHT = 0.35

CANDIDATE_WEIGHTS = {
    "project_experience": 60,
    "skills": 10,
    "experience": 25,
    "education": 5,
}

ENTRY_TYPE_WEIGHT = {
    "experience": 2.00,
    "internship": 1.35,
    "research": 1.25,
    "project": 0.85,
}

REAL_WORLD_EXPERIENCE_FACTOR = {
    "professional": 1.00,
    "internship_only": 0.88,
    "project_only": 0.78,
}

SIMILARITY_LOW = 0.22
SIMILARITY_HIGH = 0.55

TOP_K_RESPONSIBILITIES = 3
ENTRY_SKILL_TARGET = 4

# ----------------------------- LOAD JOB SPEC -----------------------------


class Spec:
    pass


def load_spec(path, jd_override=None):
    with open(path, encoding="utf-8") as file:
        raw = json.load(file)

    spec = Spec()
    spec.role = raw.get("role", "")
    spec.must, spec.preferred = parse_skill_groups(raw)

    spec.responsibilities = []
    responsibilities = (
        raw.get("responsibilities")
        or raw.get("should_be_able_to")
        or raw.get("what_candidate_should_do")
        or []
    )

    for item in responsibilities:
        if isinstance(item, str):
            text, weight = item, 1.0
        else:
            text = item.get("text", "")
            weight = float(item.get("weight", 1.0))
        keys = content_stems(text) - GENERIC_STEMS
        if text.strip() and keys:
            spec.responsibilities.append(
                {"text": text.strip(), "weight": weight, "keys": keys}
            )

    spec.full_responsibility_text = " ".join(
        item["text"] for item in spec.responsibilities
    ).strip()

    experience = raw.get("experience") or {}
    spec.has_experience = bool(experience)
    spec.min_years = float(experience.get("min_years", 0))
    spec.max_years = float(experience.get("max_years", 99))
    spec.internships_count = bool(experience.get("internships_count", True))

    education = raw.get("education") or {}
    spec.edu_fields = [
        term_pattern(str(field)) for field in education.get("fields", [])
    ]
    spec.equiv_exp = bool(education.get("equivalent_experience", True))

    jd_text = jd_override or raw.get("jd_text", "")
    jd_file = raw.get("jd_file")
    if not jd_text and jd_file and os.path.exists(jd_file):
        with open(jd_file, encoding="utf-8") as file:
            jd_text = file.read()
    spec.jd_text = normalize(jd_text)

    return spec


# ----------------------------- RESUME ENTRIES -----------------------------


def normalize_entry(item, default_type):
    if isinstance(item, str):
        text = normalize(item).strip()
        title = text.splitlines()[0].strip() if text else "Untitled entry"
    elif isinstance(item, dict):
        text = normalize(
            item.get("text") or item.get("description") or item.get("content") or ""
        ).strip()
        title = str(item.get("title") or item.get("name") or "").strip()
        if not title:
            title = text.splitlines()[0].strip() if text else "Untitled entry"
    else:
        return None

    if not text:
        return None

    lower = (title + " " + text[:500]).lower()
    if default_type == "experience":
        kind = "internship" if re.search(r"\bintern(ship)?\b", lower) else "experience"
    else:
        kind = "research" if "research" in lower else "project"

    return {"title": title, "text": text, "type": kind}


class ResumeDoc:
    def __init__(self, resume):
        self.resume = resume
        self.prefilter = resume.get("_prefilter") or {}
        self.raw = normalize(resume.get("raw_text", ""))
        self.sections = resume.get("sections") or {}

        # Stage 0 already called ensure_entries(), so projects/experience are guaranteed populated
        self.projects = [
            e
            for e in (normalize_entry(i, "project") for i in resume.get("projects", []))
            if e
        ]
        self.experience_entries = [
            e
            for e in (
                normalize_entry(i, "experience") for i in resume.get("experience", [])
            )
            if e
        ]
        self.entries = self.projects + self.experience_entries

        self.skills_text = normalize(self.sections.get("SKILLS", ""))
        cert_text = "\n".join(
            v for k, v in self.sections.items() if "CERT" in k.upper()
        )
        entry_text = "\n".join(item["text"] for item in self.entries)
        self.full_text = f"{self.raw}\n{self.skills_text}\n{cert_text}\n{entry_text}"


# ----------------------------- ENTRY & TECH SCORING -----------------------------


def combined_tech_score(must_groups, preferred_groups, text, top_k=None):
    must_detail, pref_detail, scored_items = {}, {}, []

    for group in must_groups:
        credit, via, occurrences = skill_group_credit(group, text)
        must_detail[group["name"]] = {
            "credit": round(credit, 3),
            "matched_via": via,
            "occurrences": occurrences,
            "mandatory": group["mandatory"],
        }
        scored_items.append((group["weight"] * 1.0, credit))

    for group in preferred_groups:
        credit, via, occurrences = skill_group_credit(group, text)
        pref_detail[group["name"]] = {
            "credit": round(credit, 3),
            "matched_via": via,
            "occurrences": occurrences,
            "mandatory": group["mandatory"],
        }
        scored_items.append((group["weight"] * 0.5, credit))

    if not scored_items:
        return None, {"mandatory": must_detail, "preferred": pref_detail}

    if top_k is not None:
        scored_items.sort(key=lambda x: x[0] * x[1], reverse=True)
        scored_items = scored_items[:top_k]

    numerator = sum(w * c for w, c in scored_items)
    denominator = sum(w for w, _ in scored_items)
    return (numerator / denominator if denominator else None), {
        "mandatory": must_detail,
        "preferred": pref_detail,
    }


def calibrated_similarity(cosine_score):
    value = (cosine_score - SIMILARITY_LOW) / (SIMILARITY_HIGH - SIMILARITY_LOW)
    return max(0.0, min(1.0, value))


def load_transformer(model_name):
    model_name = str(model_name)

    return SentenceTransformer(
        model_name,
        local_files_only=os.path.exists(model_name),
    )


def encode_texts(model, texts, batch_size=32):
    if not texts:
        return None
    return model.encode(
        texts,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=batch_size,
    )


def score_entries(doc, spec, semantic_results):
    results = []
    for index, entry in enumerate(doc.entries):
        semantic = (
            semantic_results[index]
            if index < len(semantic_results)
            else {
                "responsibility_score": None,
                "whole_responsibility_score": None,
                "whole_responsibility_cosine": None,
                "responsibility_matches": [],
            }
        )

        tech_score, tech_detail = combined_tech_score(
            spec.must, spec.preferred, entry["text"], top_k=ENTRY_SKILL_TARGET
        )

        matches = semantic["responsibility_matches"]
        if matches:
            top_matches = matches[:TOP_K_RESPONSIBILITIES]
            w_sum = sum((m["score"] / 100.0) * m["weight"] for m in top_matches)
            w_tot = sum(m["weight"] for m in top_matches)
            line_resp_score = w_sum / w_tot if w_tot else None
        else:
            line_resp_score = None

        whole_resp_score = semantic.get("whole_responsibility_score")

        resp_parts = []
        if line_resp_score is not None:
            resp_parts.append((RESPONSIBILITY_LINE_WEIGHT, line_resp_score))
        if whole_resp_score is not None:
            resp_parts.append((RESPONSIBILITY_WHOLE_WEIGHT, whole_resp_score))

        responsibility_score = (
            sum(w * s for w, s in resp_parts) / sum(w for w, _ in resp_parts)
            if resp_parts
            else None
        )

        dimensions = []
        if responsibility_score is not None:
            dimensions.append((ENTRY_RESPONSIBILITY_WEIGHT, responsibility_score))
        if tech_score is not None:
            dimensions.append((ENTRY_TECH_WEIGHT, tech_score))

        entry_score = (
            sum(w * s for w, s in dimensions) / sum(w for w, _ in dimensions)
            if dimensions
            else 0.0
        )

        results.append(
            {
                "title": entry["title"],
                "type": entry["type"],
                "score": round(entry_score * 100, 2),
                "responsibility_similarity": (
                    round(responsibility_score * 100, 2)
                    if responsibility_score is not None
                    else None
                ),
                "top_k_line_similarity": (
                    round(line_resp_score * 100, 2)
                    if line_resp_score is not None
                    else None
                ),
                "whole_responsibility_similarity": (
                    round(whole_resp_score * 100, 2)
                    if whole_resp_score is not None
                    else None
                ),
                "whole_responsibility_cosine": semantic.get(
                    "whole_responsibility_cosine"
                ),
                "tech_stack_similarity": (
                    round(tech_score * 100, 2) if tech_score is not None else None
                ),
                "responsibility_matches": matches,
                "tech_stack_matches": tech_detail,
                "text": entry["text"],
            }
        )

    return results


def aggregate_entry_scores(entry_scores):
    if not entry_scores:
        return None
    numerator = denominator = 0.0
    for entry in entry_scores:
        base_weight = ENTRY_TYPE_WEIGHT.get(entry["type"], 1.0)
        relevance_weight = 0.10 + (entry["score"] / 100.0) ** 2
        weight = base_weight * relevance_weight
        numerator += weight * (entry["score"] / 100.0)
        denominator += weight
    return numerator / denominator if denominator else None


# ----------------------------- EXPERIENCE & EDUCATION -----------------------------

MONTHS = {
    month: index + 1
    for index, month in enumerate(
        "jan feb mar apr may jun jul aug sep oct nov dec".split()
    )
}

DATE_TOKEN = (
    r"(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)"
    r"[a-z]*\.?\s*,?\s*\d{4}|\d{1,2}/\d{4})"
)

RANGE_RE = re.compile(
    r"(?P<start>" + DATE_TOKEN + r")\s*(?:–|—|-|\bto\b|\buntil\b)\s*"
    r"(?P<end>" + DATE_TOKEN + r"|present|current|till date|now|ongoing)",
    re.I,
)

INTERN_RE = re.compile(r"\bintern(ship)?s?\b", re.I)
EXPLICIT_YEARS = re.compile(
    r"(\d+(?:\.\d+)?)\s*\+?\s*years?\s+of\s+(?:\w+\s+){0,3}experience", re.I
)


def month_index(value, as_of):
    value = value.strip().lower()
    if re.match(r"(present|current|till|now|ongoing)", value):
        return as_of.year * 12 + as_of.month
    match = re.match(r"(\d{1,2})/(\d{4})", value)
    if match:
        return int(match.group(2)) * 12 + min(max(int(match.group(1)), 1), 12)
    match = re.search(r"([a-z]+)\.?\s*,?\s*(\d{4})", value)
    if not match:
        raise ValueError("Unrecognized date: " + value)
    return int(match.group(2)) * 12 + MONTHS[match.group(1)[:3]]


def calculate_experience_years(doc, spec, as_of):
    intervals = []
    for entry in doc.experience_entries:
        text = entry["text"]
        if not spec.internships_count and (
            entry["type"] == "internship" or INTERN_RE.search(text)
        ):
            continue
        for match in RANGE_RE.finditer(text):
            try:
                start = month_index(match.group("start"), as_of)
                end = month_index(match.group("end"), as_of)
            except (ValueError, KeyError):
                continue
            if end >= start:
                intervals.append((start, end))

    intervals.sort()
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    months = sum(end - start + 1 for start, end in merged)
    years = months / 12.0
    explicit = [float(v) for v in EXPLICIT_YEARS.findall(doc.raw)]
    return max(years, max(explicit)) if explicit else years


def real_world_experience_factor(doc):
    if any(e["type"] == "experience" for e in doc.experience_entries):
        return REAL_WORLD_EXPERIENCE_FACTOR["professional"]
    if any(e["type"] == "internship" for e in doc.experience_entries):
        return REAL_WORLD_EXPERIENCE_FACTOR["internship_only"]
    return REAL_WORLD_EXPERIENCE_FACTOR["project_only"]


def experience_fit(years, spec):
    if not spec.has_experience:
        return None
    if years <= 0:
        return 0.0
    if years < 0.5 * max(spec.min_years, 0.5):
        return 0.50
    if years < spec.min_years:
        return 0.70
    if years <= spec.max_years:
        return 1.0
    return max(0.35, 1.0 - 0.12 * (years - spec.max_years))


DEGREE_PATTERNS = [
    re.compile(
        r"\b(B\.?\s?Tech|M\.?\s?Tech|B\.E\.?|B\.S\.?|M\.S\.?|"
        r"B\.?Sc|M\.?Sc|MBA|BBA|B\.?Com|M\.?Com|Ph\.?D)\b",
        re.I,
    ),
    re.compile(r"\b(bachelor|master|doctor)\b", re.I),
]


def education_score(spec, doc, years):
    if not spec.edu_fields:
        return None
    score = 0.10
    raw = doc.raw
    for pattern in DEGREE_PATTERNS:
        for match in pattern.finditer(raw):
            score = max(score, 0.50)
            nearby = raw[max(0, match.start() - 100) : min(len(raw), match.end() + 180)]
            if any(field.search(nearby) for field in spec.edu_fields):
                score = 1.0
    if score < 1.0 and spec.equiv_exp and years >= spec.min_years:
        score = max(score, 0.80)
    return score


# ----------------------------- CANDIDATE SCORING -----------------------------


def score_candidate(doc, spec, semantic_results, as_of):
    entry_scores = score_entries(doc, spec, semantic_results)
    aggregate_entries = aggregate_entry_scores(entry_scores)

    # Reuse whole-resume skill coverage computed by Stage 0 when available
    if "must_coverage" in doc.prefilter and doc.prefilter["must_coverage"] is not None:
        skill_score = doc.prefilter["must_coverage"]
        skill_details = doc.prefilter.get("must_detail", {})
    elif spec.must:
        skill_score, skill_details = weighted_skill_coverage(spec.must, doc.full_text)
    elif spec.preferred:
        skill_score, skill_details = weighted_skill_coverage(
            spec.preferred, doc.full_text
        )
    else:
        skill_score, skill_details = None, {}

    years = calculate_experience_years(doc, spec, as_of)
    exp_score = experience_fit(years, spec)
    edu_score = education_score(spec, doc, years)

    dimensions = {}
    if aggregate_entries is not None:
        dimensions["project_experience"] = aggregate_entries
    if skill_score is not None:
        dimensions["skills"] = skill_score
    if exp_score is not None:
        dimensions["experience"] = exp_score
    if edu_score is not None:
        dimensions["education"] = edu_score

    if not dimensions:
        total = 0.0
    else:
        weight_sum = sum(CANDIDATE_WEIGHTS[key] for key in dimensions)
        total = (
            100.0
            * sum(CANDIDATE_WEIGHTS[key] * value for key, value in dimensions.items())
            / weight_sum
        )

    # Stage 0 already filtered out missing-mandatory and <15% coverage candidates
    experience_factor = real_world_experience_factor(doc)
    final_score = total * experience_factor

    weight_sum = sum(CANDIDATE_WEIGHTS[k] for k in dimensions) if dimensions else 1.0
    breakdown = {
        key: round(100.0 * CANDIDATE_WEIGHTS[key] * value / weight_sum, 2)
        for key, value in dimensions.items()
    }

    return {
        "score": int(round(final_score)),
        "uncapped_score": round(total, 2),
        "score_after_experience_penalty": round(final_score, 2),
        "real_world_experience_factor": experience_factor,
        "prefilter_score": doc.prefilter.get("score"),
        "breakdown": breakdown,
        "years_experience": round(years, 2),
        "overall_skill_coverage": (
            round(skill_score * 100, 2) if skill_score is not None else None
        ),
        "skill_details": skill_details,
        "project_experience_score": (
            round(aggregate_entries * 100, 2) if aggregate_entries is not None else None
        ),
        "individual_entries": sorted(
            entry_scores, key=lambda item: item["score"], reverse=True
        ),
    }


# ----------------------------- MAIN -----------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Stage 1: Transformer-based project and experience resume scorer"
    )
    parser.add_argument(
        "input",
        nargs="?",
        default=DEFAULT_INPUT,
        help="Filtered resumes JSON from Stage 0",
    )
    parser.add_argument(
        "--spec", default=DEFAULT_SPEC, help="Recruiter JD specification JSON"
    )
    parser.add_argument(
        "--out", default=DEFAULT_OUTPUT, help="Compact ranking JSON output"
    )
    parser.add_argument(
        "--details",
        default=DEFAULT_DETAILS,
        help="Detailed JSON output, including each project/job score",
    )
    parser.add_argument("--jd", default=None, help="Optional path to full JD text")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help="SentenceTransformer model name or path"
    )
    parser.add_argument(
        "--as-of",
        default=None,
        help="YYYY-MM-DD date used for Present in experience ranges",
    )
    args = parser.parse_args()

    as_of = date.fromisoformat(args.as_of) if args.as_of else date.today()
    jd_override = None
    if args.jd:
        with open(args.jd, encoding="utf-8") as file:
            jd_override = file.read()
    spec = load_spec(args.spec, jd_override)

    with open(args.input, encoding="utf-8") as file:
        resumes = json.load(file)
    if isinstance(resumes, dict):
        resumes = [resumes]

    # Stage 0 already dropped failed/empty resumes
    docs = [
        (resume.get("filename", "unknown"), ResumeDoc(resume)) for resume in resumes
    ]
    all_entries = [entry for _, doc in docs for entry in doc.entries]

    semantic_by_resume = []
    if spec.responsibilities and all_entries:
        model = load_transformer(args.model)

        responsibility_texts = [item["text"] for item in spec.responsibilities] + [
            spec.full_responsibility_text
        ]
        responsibility_embeddings = encode_texts(model, responsibility_texts)
        entry_embeddings = encode_texts(model, [e["text"] for e in all_entries])

        from sentence_transformers import util

        matrix = (
            util.cos_sim(responsibility_embeddings, entry_embeddings).cpu().tolist()
        )
        num_lines = len(spec.responsibilities)
        whole_row = matrix[num_lines]

        cursor = 0
        for _, doc in docs:
            count_entries = len(doc.entries)
            per_entry_results = []

            for entry_index in range(count_entries):
                col = cursor + entry_index
                matches = []
                weighted_sum = 0.0
                total_weight = 0.0

                for resp_index, responsibility in enumerate(spec.responsibilities):
                    cosine = float(matrix[resp_index][col])
                    calibrated = calibrated_similarity(cosine)
                    weight = responsibility["weight"]
                    weighted_sum += calibrated * weight
                    total_weight += weight
                    matches.append(
                        {
                            "responsibility": responsibility["text"],
                            "cosine_similarity": round(cosine, 4),
                            "score": round(calibrated * 100, 2),
                            "weight": weight,
                        }
                    )

                whole_cosine = float(whole_row[col])
                per_entry_results.append(
                    {
                        "responsibility_score": (
                            weighted_sum / total_weight if total_weight else None
                        ),
                        "whole_responsibility_score": calibrated_similarity(
                            whole_cosine
                        ),
                        "whole_responsibility_cosine": round(whole_cosine, 4),
                        "responsibility_matches": sorted(
                            matches, key=lambda item: item["score"], reverse=True
                        ),
                    }
                )

            semantic_by_resume.append(per_entry_results)
            cursor += count_entries
    else:
        semantic_by_resume = [
            [
                {
                    "responsibility_score": None,
                    "whole_responsibility_score": None,
                    "whole_responsibility_cosine": None,
                    "responsibility_matches": [],
                }
                for _ in doc.entries
            ]
            for _, doc in docs
        ]

    results = {
        filename: score_candidate(doc, spec, semantic_by_resume[index], as_of)
        for index, (filename, doc) in enumerate(docs)
    }

    ordered = sorted(results.items(), key=lambda item: item[1]["score"], reverse=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as file:
        json.dump(
            {filename: {"score": result["score"]} for filename, result in ordered},
            file,
            indent=4,
            ensure_ascii=False,
        )

    if args.details:
        os.makedirs(os.path.dirname(os.path.abspath(args.details)), exist_ok=True)
        with open(args.details, "w", encoding="utf-8") as file:
            json.dump(dict(ordered), file, indent=4, ensure_ascii=False)

    print(f"\nCandidate ranking ({len(ordered)} Stage-0 survivors scored)")
    print("-" * 55)
    for rank, (filename, result) in enumerate(ordered, start=1):
        print(f"{rank:>3}. {result['score']:>3}/100  {filename}")

    print("\nSaved ranking:", args.out)
    if args.details:
        print("Saved detailed report:", args.details)


if __name__ == "__main__":
    main()
