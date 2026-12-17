#!/usr/bin/env python3
"""
Stage 0: Fast lexical pre-filter (no transformer, no GPU).

Goal: remove roughly 60-70% of clearly irrelevant resumes cheaply, BEFORE the
expensive Stage 1 bi-encoder runs. It is deliberately lenient: it prefers a few
false positives over dropping a good candidate.

Reads : parsed_resumes.json  + JD.json  (same files Stage 1 uses)
Writes: parsed_resumes_filtered.json    (same format -> feed this to Stage 1)
        prefilter_report.json           (every candidate, score, decision, reason)

How a candidate is judged (all pure text matching, very fast):
1. Hard knockouts : failed parse, almost no text, missing a MANDATORY skill,
                      or almost none of the must-have skills present.
2. Score (0..1)   : 50% must-have skill coverage (with alternatives/related)
                      10% preferred skill coverage
                      30% TF-IDF similarity between JD and best resume entries
                      10% work-evidence signal (jobs/internships > projects)
3. Cut            : keep the top KEEP_RATIO of ALL resumes (ties included),
                      plus anyone scoring >= RESCUE_SCORE (safety net).

Usage:
  python stage0_prefilter.py
  python stage0_prefilter.py --keep-ratio 0.30 --min-keep 5
  python stage1.py D:\\resume_project\\parsed_resumes_filtered.json
"""

from config import *

import argparse
import json
import math
import os
import re
from collections import Counter
from functools import lru_cache

# ----------------------------- DEFAULT PATHS -----------------------------

DEFAULT_INPUT = PARSED_RESUME_PATH
DEFAULT_SPEC = JD_JSON
DEFAULT_OUT = r"D:\resume_project\parsed_resumes_filtered.json"
DEFAULT_REPORT = r"D:\resume_project\prefilter_report.json"

# ----------------------------- SETTINGS -----------------------------

KEEP_RATIO = 0.50  # keep top 35% of all resumes (=> ~65% filtered out)
MIN_KEEP = 5  # never keep fewer than this (matters for small batches)
RESCUE_SCORE = 0.75  # anyone at/above this is kept even if below the cut
MIN_TEXT_CHARS = 300  # shorter than this = unreadable / empty parse
MIN_MUST_COVERAGE = 0.15  # below this fraction of must-have skills -> knockout

W_MUST = 0.50
W_PREF = 0.10
W_LEX = 0.30
W_EVID = 0.10

LEX_SATURATION = 0.20  # TF-IDF cosine at/above this counts as full marks
ALT_FACTOR = 1.0  # alternatives from JD.json treated as full synonyms (1.0)
RELATED_FACTOR = 0.65

# ----------------------------- TERM KNOWLEDGE -----------------------------

SYNONYM_SETS = [
    ["postgresql", "postgres"],
    ["kubernetes", "k8s"],
    ["javascript", "js"],
    ["typescript", "ts"],
    ["machine learning", "ml"],
    ["natural language processing", "nlp"],
    ["large language model", "large language models", "llm", "llms"],
    ["amazon web services", "aws"],
    ["google cloud", "gcp", "google cloud platform"],
    ["mongodb", "mongo"],
    ["node.js", "nodejs", "node"],
    ["oauth", "oauth2", "oauth 2.0"],
    ["ci/cd", "cicd", "continuous integration", "continuous delivery"],
    ["rest api", "restful", "rest apis", "restful api"],
    ["scikit-learn", "sklearn", "scikit learn"],
    ["react", "react.js", "reactjs"],
    ["vue", "vue.js", "vuejs"],
    ["c++", "cpp"],
    ["c#", "csharp"],
    [
        "vector search",
        "vector database",
        "vector db",
        "semantic search",
        "vector similarity",
        "vector store",
    ],
    ["embeddings", "embedding", "sentence-transformer", "sentence transformers"],
    ["authentication", "authorization", "auth"],
    ["docker", "containerization", "containerisation", "containers"],
    ["mlops", "ml ops"],
    ["devops", "dev ops"],
    ["power bi", "powerbi"],
    ["gen ai", "generative ai"],
    ["huggingface", "hugging face"],
]

# Extra, deliberately LOOSE synonyms used only by this pre-filter, so that real
# candidates are not dropped because of wording differences.
PREFILTER_EXTRA_SYNONYMS = [
    [
        "ai agents",
        "agentic ai",
        "multi-agent systems",
        "multi-agent system",
        "agentic workflows",
        "agentic",
        "agents",
    ],
    ["fine-tuning", "fine-tuned", "finetuning", "finetuned", "lora", "peft"],
    [
        "asynchronous processing",
        "async",
        "asynchronous",
        "job queue",
        "task queue",
        "message queue",
    ],
    ["openai", "openai api", "gpt", "chatgpt"],
    ["gemini", "gemini api", "google gemini"],
    ["model evaluation", "llm evaluation", "evaluation pipeline", "evaluation"],
    [
        "deep learning",
        "neural network",
        "neural networks",
        "cnn",
        "transformer",
        "transformers",
    ],
    ["vector search", "faiss", "chroma", "chromadb", "pinecone", "pgvector"],
    ["cloud", "aws", "azure", "gcp", "oracle cloud"],
]

STOP = set(
    """
a an and are as at be been by for from has have in into is it its of on or
that the their to with within across over per via using use used able ability
etc including such than then this these those will should must can may also
both each other more most very well new
""".split()
)

GENERIC = set(
    """
develop developed developing build built building design designed designing
implement implemented implementing create created creating work worked working
experience experienced strong good knowledge understanding familiarity familiar
proficient proficiency skill skills candidate role responsible responsibilities
different
""".split()
)

SUFFIXES = (
    "ization",
    "isation",
    "ations",
    "ation",
    "ments",
    "ment",
    "ings",
    "ing",
    "ies",
    "ied",
    "ers",
    "er",
    "ed",
    "es",
    "s",
    "ly",
    "e",
)


def stem(word):
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            base = word[: -len(suffix)]
            return base + "y" if suffix in ("ies", "ied") else base
    return word


def tokens(text):
    return re.findall(r"[a-z][a-z0-9+#]*|\d+", (text or "").lower())


GENERIC_STEMS = {stem(t) for t in GENERIC}


def stem_counts(text):
    return Counter(
        stem(t)
        for t in tokens(text)
        if len(t) > 1
        and not t.isdigit()
        and t not in STOP
        and stem(t) not in GENERIC_STEMS
    )


def normalize(text):
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text or "")
    for pattern, replacement in [
        (r"fastapl", "fastapi"),
        (r"openal", "openai"),
        (r"asyne", "async"),
        (r"langraph", "langgraph"),
    ]:
        text = re.sub(pattern, replacement, text, flags=re.I)
    return text


@lru_cache(maxsize=None)
def term_pattern(term):
    parts = [re.escape(p) for p in re.split(r"[\s\-]+", term.strip()) if p]
    body = r"[\s\-]*".join(parts)
    return re.compile(r"(?<![A-Za-z0-9])(?:" + body + r")s?(?![A-Za-z0-9])", re.I)


def count(terms, text):
    return sum(len(term_pattern(t).findall(text or "")) for t in terms)


def dedupe_terms(terms, exclude=()):
    seen = {t.lower() for t in exclude}
    result = []
    for term in terms:
        if term.lower() not in seen:
            seen.add(term.lower())
            result.append(term)
    return result


def build_syn_index(extra_sets):
    index = {}
    groups = (
        SYNONYM_SETS
        + PREFILTER_EXTRA_SYNONYMS
        + [list(map(str, group)) for group in extra_sets]
    )
    for group in groups:
        for member in group:
            index.setdefault(member.lower(), set()).update(group)
    return index


def split_skill(name):
    inner = []
    for group in re.findall(r"\(([^)]*)\)", name):
        inner += re.split(r"\s*/\s*|\s*,\s*|\s+or\s+", group)
    base = re.sub(r"\([^)]*\)", " ", name)
    parts = re.split(r"\s+/\s+|\s*,\s*|\s+or\s+|\s*;\s*", base)
    return [p.strip() for p in parts + inner if p and p.strip()]


def variants(term, synonym_index):
    result = [term]
    no_version = re.sub(r"\s+v?\d{1,2}(\.\d+)*\+?$", "", term, flags=re.I).strip()
    if no_version and no_version != term:
        result.append(no_version)
    if term.lower().endswith(".js"):
        result += [term[:-3] + "js", term[:-3]]
    for item in list(result):
        result += sorted(synonym_index.get(item.lower(), []))
    return result


def expand_skill(name, synonym_index):
    terms = []
    for part in split_skill(name):
        terms += variants(part, synonym_index)
    return dedupe_terms(terms)


def build_group(item, synonym_index):
    if isinstance(item, str):
        item = {"skill": item}
    name = item.get("skill") or item.get("name")
    if not name:
        raise ValueError(f"Invalid skill entry in JD: {item}")

    primary = expand_skill(str(name), synonym_index)
    alternatives, related = [], []
    for alt in item.get("alternatives", item.get("alternates", [])):
        alternatives += expand_skill(str(alt), synonym_index)
    for rel in item.get("related", []):
        related += expand_skill(str(rel), synonym_index)

    alternatives = dedupe_terms(alternatives, primary)
    related = dedupe_terms(related, primary + alternatives)
    return {
        "name": str(name),
        "weight": float(item.get("weight", 1.0)),
        "mandatory": bool(item.get("mandatory", False)),
        "primary": primary,
        "alt": alternatives,
        "related": related,
    }


def skill_group_credit(group, text):
    """Exact = 1.0, alternative = 1.0 (full synonym), related = 0.65."""
    best = 0.0
    for tier, factor in (
        ("primary", 1.0),
        ("alt", ALT_FACTOR),
        ("related", RELATED_FACTOR),
    ):
        terms = group[tier]
        if not terms:
            continue
        found = count(terms, text)
        if found:
            best = max(best, factor * (0.75 + 0.25 * min(1.0, found / 3.0)))
    return best


def weighted_coverage(groups, text):
    num = den = 0.0
    detail = {}
    for group in groups:
        credit = skill_group_credit(group, text)
        num += group["weight"] * credit
        den += group["weight"]
        detail[group["name"]] = round(credit, 3)
    return (num / den if den else None), detail


# ----------------------------- JD LOADING -----------------------------


def load_spec(path):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    # Register JD.json "alternatives" directly into the synonym index
    extra_syn_groups = list(raw.get("synonyms", []))
    for section in ("must_have", "skills", "preferred", "nice_to_have"):
        for item in raw.get(section, []):
            if isinstance(item, dict):
                name = item.get("skill") or item.get("name")
                alts = item.get("alternatives") or item.get("alternates") or []
                if name and alts:
                    base_parts = split_skill(str(name))
                    extra_syn_groups.append(base_parts + [str(a) for a in alts])

    syn_index = build_syn_index(extra_syn_groups)
    must = [
        build_group(i, syn_index) for i in raw.get("must_have", raw.get("skills", []))
    ]
    pref = [
        build_group(i, syn_index)
        for i in raw.get("preferred", raw.get("nice_to_have", []))
    ]

    resp = (
        raw.get("responsibilities")
        or raw.get("should_be_able_to")
        or raw.get("what_candidate_should_do")
        or []
    )
    resp_texts = [r if isinstance(r, str) else str(r.get("text", "")) for r in resp]

    skill_terms = []
    for g in must + pref:
        skill_terms += g["primary"] + g["alt"]

    query = " ".join([str(raw.get("role", ""))] + resp_texts + skill_terms)
    return must, pref, normalize(query)


# ----------------------------- RESUME HELPERS -----------------------------

RANGE_RE = re.compile(
    r"(?:[a-z]{3,9}\.?\s*,?\s*)?(?:19|20)\d{2}\s*(?:–|—|-|\bto\b)\s*"
    r"(?:present|current|till date|now|(?:[a-z]{3,9}\.?\s*,?\s*)?(?:19|20)\d{2})",
    re.I,
)
WORK_RE = re.compile(
    r"\b(intern(ship)?|engineer|developer|analyst|consultant|sde|scientist|"
    r"trainee|contributor|associate|administrator)\b",
    re.I,
)


def looks_like_work_history(text):
    return bool(RANGE_RE.search(text) and WORK_RE.search(text))


def resume_text(resume):
    raw = normalize(resume.get("raw_text", ""))
    if len(raw) < MIN_TEXT_CHARS:
        sections = resume.get("sections") or {}
        raw += "\n" + normalize("\n".join(str(v) for v in sections.values()))
    return raw


def entry_texts(resume):
    texts = []
    for key in ("projects", "experience"):
        for item in resume.get(key) or []:
            if isinstance(item, str):
                t = item
            elif isinstance(item, dict):
                t = (
                    item.get("text")
                    or item.get("description")
                    or item.get("content")
                    or ""
                )
            else:
                t = ""
            t = normalize(t).strip()
            if t:
                texts.append(t)
    return texts


def chunk_text(text, size=900):
    chunks, current = [], ""
    for line in text.splitlines():
        if len(current) + len(line) > size and current:
            chunks.append(current)
            current = ""
        current += line + "\n"
    if current.strip():
        chunks.append(current)
    return chunks


def ensure_entries(resume, text):
    """
    Some parser outputs leave projects/experience empty even though the resume has
    real content (e.g. work history under the header). Add ONE fallback entry so
    Stage 1/2 do not silently drop the candidate.
    """
    out = dict(resume)
    if (out.get("projects") or []) or (out.get("experience") or []):
        return out, False

    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "Resume")
    entry = {"title": first[:120], "text": text.strip()}
    if looks_like_work_history(text):
        out["experience"] = [entry]
    else:
        out["projects"] = [entry]
    return out, True


def evidence_level(resume, text):
    if resume.get("experience"):
        return 1.0
    if looks_like_work_history(text):
        return 0.8
    if resume.get("projects"):
        return 0.5
    return 0.2


# ----------------------------- TF-IDF -----------------------------


def build_idf(counters):
    n = len(counters)
    df = Counter()
    for c in counters:
        df.update(c.keys())
    return {t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}


def tfidf_vec(counter, idf):
    return {t: (1.0 + math.log(c)) * idf.get(t, 1.0) for t, c in counter.items()}


def cosine(a, b):
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(v * b.get(t, 0.0) for t, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


# ----------------------------- MAIN -----------------------------


def main():
    ap = argparse.ArgumentParser(description="Stage 0 lexical pre-filter")
    ap.add_argument("input", nargs="?", default=DEFAULT_INPUT)
    ap.add_argument("--spec", default=DEFAULT_SPEC)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--report", default=DEFAULT_REPORT)
    ap.add_argument("--keep-ratio", type=float, default=KEEP_RATIO)
    ap.add_argument("--min-keep", type=int, default=MIN_KEEP)
    ap.add_argument("--rescue-score", type=float, default=RESCUE_SCORE)
    ap.add_argument(
        "--no-mandatory-knockout",
        action="store_true",
        help="Do not hard-drop candidates missing a mandatory skill (score penalty only)",
    )
    args = ap.parse_args()

    must, pref, query_text = load_spec(args.spec)

    with open(args.input, encoding="utf-8") as f:
        resumes = json.load(f)
    if isinstance(resumes, dict):
        resumes = [resumes]
    total = len(resumes)

    records = []
    for idx, resume in enumerate(resumes):
        rec = {
            "idx": idx,
            "filename": resume.get("filename", f"resume_{idx}"),
            "resume": resume,
            "knockout": None,
            "text": "",
            "units": [],
            "missing_mandatory": [],
        }
        if resume.get("status", "success") != "success":
            rec["knockout"] = "resume parsing failed"
        else:
            rec["text"] = resume_text(resume)
            if len(rec["text"].strip()) < MIN_TEXT_CHARS:
                rec["knockout"] = f"almost no text (<{MIN_TEXT_CHARS} chars)"
        records.append(rec)

    # Units for TF-IDF: each project/experience entry, or chunks of raw text
    for rec in records:
        if rec["knockout"]:
            continue
        units = entry_texts(rec["resume"]) or chunk_text(rec["text"])
        rec["units"] = [stem_counts(u) for u in units if u.strip()]

    query_counter = stem_counts(query_text)
    corpus = [c for r in records for c in r["units"]] + [query_counter]
    idf = build_idf(corpus)
    query_vec = tfidf_vec(query_counter, idf)

    # Score everyone
    for rec in records:
        if rec["knockout"]:
            rec["score"] = 0.0
            rec["parts"] = {}
            continue

        text = rec["text"]
        must_cov, must_detail = weighted_coverage(must, text)
        pref_cov, _ = weighted_coverage(pref, text) if pref else (None, {})

        sims = sorted(
            (cosine(query_vec, tfidf_vec(c, idf)) for c in rec["units"]), reverse=True
        )
        best = sims[0] if sims else 0.0
        second = sims[1] if len(sims) > 1 else 0.0
        lex = min(1.0, (0.7 * best + 0.3 * second) / LEX_SATURATION)

        evid = evidence_level(rec["resume"], text)

        parts = []
        if must_cov is not None:
            parts.append((W_MUST, must_cov))
        if pref_cov is not None:
            parts.append((W_PREF, pref_cov))
        parts.append((W_LEX, lex))
        parts.append((W_EVID, evid))
        score = sum(w * v for w, v in parts) / sum(w for w, _ in parts)

        rec["score"] = score
        rec["parts"] = {
            "must_coverage": None if must_cov is None else round(must_cov, 3),
            "preferred_coverage": None if pref_cov is None else round(pref_cov, 3),
            "lexical_similarity": round(lex, 3),
            "work_evidence": evid,
        }
        rec["missing_mandatory"] = [
            g["name"]
            for g in must
            if g["mandatory"] and must_detail.get(g["name"], 0) == 0
        ]

        if rec["missing_mandatory"] and not args.no_mandatory_knockout:
            rec["knockout"] = f"missing mandatory skill(s): {rec['missing_mandatory']}"
        elif must_cov is not None and len(must) >= 3 and must_cov < MIN_MUST_COVERAGE:
            rec["knockout"] = (
                f"almost none of the must-have skills present ({must_cov:.2f})"
            )

    # Cut: top KEEP_RATIO of ALL resumes (ties included) + rescue high scorers
    alive = sorted(
        (r for r in records if not r["knockout"]),
        key=lambda r: r["score"],
        reverse=True,
    )
    keep_n = min(len(alive), max(args.min_keep, math.ceil(total * args.keep_ratio)))

    cutoff = alive[keep_n - 1]["score"] if keep_n > 0 else float("inf")
    for rec in records:
        if rec["knockout"]:
            rec["decision"], rec["reason"] = "DROP", rec["knockout"]
        elif rec["score"] >= cutoff:
            rec["decision"], rec["reason"] = "KEEP", "within top shortlist"
        elif rec["score"] >= args.rescue_score:
            rec["decision"], rec["reason"] = (
                "KEEP",
                f"rescued (score >= {args.rescue_score})",
            )
        else:
            rec["decision"] = "DROP"
            rec["reason"] = f"below cut (score {rec['score']:.3f} < {cutoff:.3f})"

    # Write survivors in the ORIGINAL file order, same schema as the parser output
    survivors = []
    for rec in records:
        if rec["decision"] != "KEEP":
            continue
        out_resume, added = ensure_entries(rec["resume"], rec["text"])
        out_resume["_prefilter"] = {
            "score": round(rec["score"], 4),
            "fallback_entry_added": added,
        }
        survivors.append(out_resume)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(survivors, f, indent=2, ensure_ascii=False)

    ordered = sorted(records, key=lambda r: r["score"], reverse=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": {
                    "total": total,
                    "kept": len(survivors),
                    "dropped": total - len(survivors),
                    "filtered_out_pct": round(
                        100.0 * (total - len(survivors)) / total, 1
                    )
                    if total
                    else 0,
                    "cutoff_score": None
                    if cutoff == float("inf")
                    else round(cutoff, 4),
                },
                "candidates": [
                    {
                        "filename": r["filename"],
                        "decision": r["decision"],
                        "reason": r["reason"],
                        "score": round(r["score"], 4),
                        "parts": r["parts"],
                        "missing_mandatory": r["missing_mandatory"],
                    }
                    for r in ordered
                ],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"Total: {total} | Kept: {len(survivors)} | Dropped: {total - len(survivors)} "
        f"({100.0 * (total - len(survivors)) / total:.0f}% filtered out)"
        if total
        else "No resumes."
    )
    print("-" * 78)
    print(f"{'Decision':<9}{'Score':<8}{'Must':<7}{'Lex':<7}Candidate / reason")
    print("-" * 78)
    for r in ordered:
        must_s = r["parts"].get("must_coverage") if r["parts"] else None
        lex_s = r["parts"].get("lexical_similarity") if r["parts"] else None
        print(
            f"{r['decision']:<9}{r['score']:<8.3f}"
            f"{'-' if must_s is None else must_s:<7}{'-' if lex_s is None else lex_s:<7}"
            f"{r['filename']}  [{r['reason']}]"
        )
    print("\nSaved filtered resumes:", args.out)
    print("Saved report          :", args.report)


if __name__ == "__main__":
    main()
