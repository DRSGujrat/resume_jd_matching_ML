#!/usr/bin/env python3
"""
Shared lexical normalization, synonym index, and JD skill-group matcher.
Used by Stage 0 (stage0_prefilter.py) and Stage 1 (stage1_scorer.py).
"""

import re
from functools import lru_cache

ALT_FACTOR = 1.0  # alternatives from JD.json count as full synonyms (1.0)
RELATED_FACTOR = 0.65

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


def content_stems(text, extra_stop=()):
    return {
        stem(t)
        for t in tokens(text)
        if len(t) > 1 and not t.isdigit() and t not in STOP and t not in extra_stop
    }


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


def split_skill(name):
    inner = []
    for group in re.findall(r"\(([^)]*)\)", name):
        inner += re.split(r"\s*/\s*|\s*,\s*|\s+or\s+", group)
    base = re.sub(r"\([^)]*\)", " ", name)
    parts = re.split(r"\s+/\s+|\s*,\s*|\s+or\s+|\s*;\s*", base)
    return [p.strip() for p in parts + inner if p and p.strip()]


def build_syn_index(raw_spec, extra_loose_sets=()):
    groups = list(SYNONYM_SETS) + [list(map(str, g)) for g in extra_loose_sets]
    groups.extend(list(map(str, g)) for g in raw_spec.get("synonyms", []))
    for section in ("must_have", "skills", "preferred", "nice_to_have"):
        for item in raw_spec.get(section, []):
            if isinstance(item, dict):
                name = item.get("skill") or item.get("name")
                alts = item.get("alternatives") or item.get("alternates") or []
                if name and alts:
                    groups.append(split_skill(str(name)) + [str(a) for a in alts])
    index = {}
    for group in groups:
        for member in group:
            index.setdefault(member.lower(), set()).update(group)
    return index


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


def build_group(item, synonym_index, default_weight=1.0):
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
        "weight": float(item.get("weight", default_weight)),
        "mandatory": bool(item.get("mandatory", False)),
        "primary": primary,
        "alt": alternatives,
        "related": related,
    }


def parse_skill_groups(raw_spec, extra_loose_sets=()):
    syn_index = build_syn_index(raw_spec, extra_loose_sets)
    must = [
        build_group(i, syn_index)
        for i in raw_spec.get("must_have", raw_spec.get("skills", []))
    ]
    pref = [
        build_group(i, syn_index)
        for i in raw_spec.get("preferred", raw_spec.get("nice_to_have", []))
    ]
    return must, pref


def skill_group_credit(group, text, alt_factor=ALT_FACTOR):
    """Exact = 1.0, alternative = 1.0 (full synonym), related = 0.65."""
    best = 0.0
    matched_via = None
    occurrences = 0
    for tier, factor in (
        ("primary", 1.0),
        ("alt", alt_factor),
        ("related", RELATED_FACTOR),
    ):
        terms = group[tier]
        if not terms:
            continue
        found = count(terms, text)
        if found:
            credit = factor * (0.75 + 0.25 * min(1.0, found / 3.0))
            if credit > best:
                best = credit
                matched_via = tier
                occurrences = found
    return best, matched_via, occurrences


def weighted_skill_coverage(groups, text, alt_factor=ALT_FACTOR):
    num = den = 0.0
    detail = {}
    for group in groups:
        credit, via, occurrences = skill_group_credit(group, text, alt_factor)
        num += group["weight"] * credit
        den += group["weight"]
        detail[group["name"]] = {
            "credit": round(credit, 3),
            "matched_via": via,
            "occurrences": occurrences,
            "mandatory": group["mandatory"],
        }
    return (num / den if den else None), detail
