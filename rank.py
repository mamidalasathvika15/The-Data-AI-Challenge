#!/usr/bin/env python3
"""
Redrob Intelligent Candidate Discovery & Ranking Challenge
============================================================
A single-command, CPU-only, no-network ranker.

Architecture (why, in one paragraph):
The JD is explicit that keyword-stuffed skill lists are a trap, that behavioral
signals matter as much as static profile data, and that several disqualifiers
(pure-research-only, consulting-only career, framework-tourism, title-chasing,
stale architects) should be actively down-weighted rather than just "not
boosted". So instead of one embedding similarity number, we build a small
transparent scorecard per candidate: (1) semantic fit between the JD's needs
and the candidate's actual career narrative (TF-IDF over career descriptions,
not just the skills array, so keyword-stuffed skills without narrative
evidence don't win), (2) hard-requirement coverage checked against career
*descriptions* (evidence of having done the work) not just self-tagged
skills, (3) an explicit red-flag detector for every disqualifier the JD names,
(4) a honeypot/data-integrity detector that hard-suppresses profiles with
internally inconsistent claims, (5) a behavioral/availability score built from
the 23 redrob_signals, and (6) logistics fit (location, notice period). These
combine into one composite score. Every rejection/boost reason is retained so
the reasoning column is generated from the same evidence that drove the score
(no separate hallucinated explanation).

Usage:
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv
"""

import argparse
import csv
import json
import math
import re
import sys
import time
from datetime import date, datetime

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

TODAY = date(2026, 7, 2)  # dataset's "current" reference date

# --------------------------------------------------------------------------
# JD knowledge base (hand-encoded from job_description.docx — this is the
# "deep job understanding" step: turning prose requirements into checkable
# signal groups instead of a flat keyword list).
# --------------------------------------------------------------------------

MUST_HAVE_TERMS = {
    "embeddings_retrieval": [
        "embedding", "sentence-transformer", "sentence transformers", "bge",
        "e5 embedding", "dense retrieval", "semantic search", "vector search",
        "retrieval system", "retrieval-augmented", "rag pipeline", "rag system",
    ],
    "vector_infra": [
        "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
        "elasticsearch", "faiss", "vector database", "hybrid search",
        "vector index", "ann index", "approximate nearest neighbor",
    ],
    "python": ["python"],
    "eval_framework": [
        "ndcg", "mrr", "map@", "mean average precision", "precision@",
        "recall@", "a/b test", "ab test", "offline evaluation",
        "online evaluation", "offline-to-online", "eval framework",
        "evaluation framework", "click-through", "ctr",
    ],
}

NICE_TO_HAVE_TERMS = {
    "llm_finetune": ["lora", "qlora", "peft", "fine-tun", "finetun"],
    "learning_to_rank": [
        "learning to rank", "learning-to-rank", "ltr model", "lambdamart",
        "ranknet", "xgboost ranker", "gradient boosted rank",
    ],
    "hr_tech": [
        "hr tech", "hrtech", "recruiting platform", "recruitment platform",
        "talent marketplace", "job marketplace", "ats ", "applicant tracking",
    ],
    "distributed_scale": [
        "distributed system", "kubernetes", "kafka", "spark", "large-scale",
        "large scale", "high-throughput inference", "inference optimization",
        "model serving",
    ],
    "open_source": [
        "open-source", "open source", "github.com", "published a paper",
        "conference talk", "blog post about", "oss contribut",
    ],
}

CORE_NARRATIVE_TEXT = """
Own the intelligence layer of a talent platform: ranking, retrieval and
matching systems that decide what recruiters see and what candidates see.
Ship a v2 ranking system that improves recruiter engagement metrics using
embeddings, hybrid retrieval and LLM-based re-ranking. Build evaluation
infrastructure: offline benchmarks, online A/B testing, recruiter feedback
loops. Deep technical depth in modern ML systems combined with a scrappy
product-engineering attitude: willing to ship a working ranker fast.
Six to eight years total experience, four to five years in applied ML/AI
roles at product companies, not pure services. Has shipped an end-to-end
ranking, search or recommendation system to real users at meaningful scale.
Strong opinions about retrieval, evaluation and LLM integration backed by
systems actually built.
"""

CONSULTING_FIRMS = ["tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini"]
TIER1_INDIA_CITIES = [
    "pune", "noida", "hyderabad", "mumbai", "delhi", "ncr", "gurgaon",
    "gurugram", "bengaluru", "bangalore",
]
CV_SPEECH_ROBOTICS_TERMS = [
    "computer vision", "image classification", "object detection",
    "speech recognition", "speech-to-text", "robotics", "autonomous",
    "slam", "lidar", "opencv",
]
NLP_IR_TERMS = [
    "nlp", "natural language", "retrieval", "search ranking", "information retrieval",
    "text classification", "embedding", "llm", "language model", "ranking system",
    "recommendation",
]
PRODUCTION_EVIDENCE_TERMS = [
    "deployed", "production", "shipped", "in prod", "real users", "at scale",
    "live traffic", "rolled out",
]
HANDS_ON_TERMS = [
    "implemented", "built", "wrote", "developed", "coded", "shipped",
    "designed and built", "engineered",
]
SENIOR_TITLE_MARKERS = ["architect", "head of", "director", "vp ", "vice president"]
RESEARCH_ONLY_MARKERS = ["research scientist", "postdoc", "phd candidate", "research intern", "academic researcher"]


def parse_date(s):
    if not s:
        return None
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except Exception:
        return None


def any_term(text, terms):
    return any(t in text for t in terms)


def count_terms(text, terms):
    return sum(1 for t in terms if t in text)


def load_candidates(path):
    cands = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cands.append(json.loads(line))
    return cands


def build_text_fields(c):
    """Split candidate text into 'narrative' (career descriptions + summary,
    i.e. evidence of real work) vs 'tags' (skills list, i.e. self-claimed).
    Keeping these separate is what lets us detect keyword-stuffing."""
    profile = c.get("profile", {})
    narrative_parts = [profile.get("headline", ""), profile.get("summary", "")]
    for job in c.get("career_history", []):
        narrative_parts.append(job.get("title", ""))
        narrative_parts.append(job.get("description", ""))
    narrative = " \n ".join(narrative_parts).lower()

    tags = " ".join(s.get("name", "") for s in c.get("skills", [])).lower()
    return narrative, tags


def skill_group_hits(narrative, tags, term_groups):
    """For each requirement group, prefer evidence in narrative (real work);
    tag-only presence counts for much less (keyword-stuffing guard)."""
    group_scores = {}
    for group, terms in term_groups.items():
        in_narrative = any_term(narrative, terms)
        in_tags = any_term(tags, terms)
        if in_narrative:
            group_scores[group] = 1.0
        elif in_tags:
            group_scores[group] = 0.25  # claimed but no narrative evidence
        else:
            group_scores[group] = 0.0
    return group_scores


def detect_honeypot(c):
    """Data-integrity checks: subtly impossible profiles."""
    flags = []
    profile = c.get("profile", {})
    yoe = profile.get("years_of_experience", 0) or 0
    career = c.get("career_history", [])
    total_months = sum(j.get("duration_months", 0) or 0 for j in career)
    total_years = total_months / 12.0

    # profile-claimed YOE wildly inconsistent with actual career history sum
    if career and yoe > total_years + 4:
        flags.append("yoe_mismatch")

    # "expert" proficiency with ~0 months of practice
    for s in c.get("skills", []):
        if s.get("proficiency") == "expert" and (s.get("duration_months") is None or s.get("duration_months", 0) <= 1):
            flags.append("expert_zero_duration")
            break

    # more than ~3 skills all "expert" but candidate has <2 years total experience
    expert_count = sum(1 for s in c.get("skills", []) if s.get("proficiency") == "expert")
    if expert_count >= 8 and yoe < 3:
        flags.append("mass_expert_low_yoe")

    # overlapping current jobs (two is_current=True) or negative duration
    current_jobs = sum(1 for j in career if j.get("is_current"))
    if current_jobs > 1:
        flags.append("multiple_current_jobs")

    for j in career:
        sd, ed = parse_date(j.get("start_date")), parse_date(j.get("end_date"))
        if sd and ed and ed < sd:
            flags.append("negative_duration_role")
            break

    return flags


def detect_red_flags(c, narrative, tags):
    """JD-explicit disqualifiers / down-weight conditions."""
    flags = []
    profile = c.get("profile", {})
    career = c.get("career_history", [])
    current_title = (profile.get("current_title") or "").lower()

    # pure research-only, no production deployment evidence anywhere
    if career and all(any_term((j.get("title", "") + " " + j.get("industry", "")).lower(), RESEARCH_ONLY_MARKERS) for j in career):
        if not any_term(narrative, PRODUCTION_EVIDENCE_TERMS):
            flags.append("pure_research_only")

    # consulting-only career (never at a product company)
    companies = [ (j.get("company") or "").lower() for j in career ]
    if companies and all(any(cf in comp for cf in CONSULTING_FIRMS) for comp in companies):
        flags.append("consulting_only_career")

    # CV/speech/robotics specialist without NLP/IR exposure
    if any_term(narrative, CV_SPEECH_ROBOTICS_TERMS) and not any_term(narrative, NLP_IR_TERMS):
        flags.append("cv_speech_robotics_no_nlp")

    # senior title, but no hands-on coding evidence recently (stale architect)
    if any_term(current_title, SENIOR_TITLE_MARKERS) and not any_term(narrative, HANDS_ON_TERMS):
        flags.append("architect_no_recent_code")

    # title-chasing: >=3 jobs, avg tenure < 18mo, escalating seniority words
    if len(career) >= 3:
        avg_tenure = sum(j.get("duration_months", 0) or 0 for j in career) / len(career)
        titles = " ".join((j.get("title") or "").lower() for j in career)
        escalation = sum(1 for w in ["senior", "staff", "principal", "lead"] if w in titles)
        if avg_tenure < 18 and escalation >= 2:
            flags.append("title_chasing")

    # recent-LLM-only "AI experience" (LangChain+OpenAI, <12mo) with no pre-LLM ML production history
    ai_skill_recent_only = True
    has_pre_llm_ml = False
    for s in c.get("skills", []):
        name = (s.get("name") or "").lower()
        dur = s.get("duration_months", 0) or 0
        if any(k in name for k in ["ml", "machine learning", "data engineering", "recommendation", "search", "ranking"]) and dur > 24:
            has_pre_llm_ml = True
        if "langchain" in name and dur > 12:
            ai_skill_recent_only = False
    if any_term(narrative, ["langchain"]) and not has_pre_llm_ml and not any_term(narrative, PRODUCTION_EVIDENCE_TERMS):
        flags.append("langchain_only_shallow")

    return flags


def logistics_score(c):
    profile = c.get("profile", {})
    sig = c.get("redrob_signals", {})
    location = (profile.get("location") or "").lower()
    country = (profile.get("country") or "").lower()

    loc_score = 0.3
    if any(city in location for city in TIER1_INDIA_CITIES):
        loc_score = 1.0
    elif country == "india":
        loc_score = 0.75 if sig.get("willing_to_relocate") else 0.5
    else:
        loc_score = 0.55 if sig.get("willing_to_relocate") else 0.15

    notice = sig.get("notice_period_days", 60) or 60
    if notice <= 30:
        notice_score = 1.0
    elif notice <= 60:
        notice_score = 0.65
    else:
        notice_score = 0.35

    return loc_score, notice_score


def behavioral_score(sig):
    def safe(v, default=0.5):
        return default if v is None else v

    last_active = parse_date(sig.get("last_active_date"))
    if last_active:
        days = (TODAY - last_active).days
        if days <= 14:
            recency = 1.0
        elif days <= 30:
            recency = 0.85
        elif days <= 90:
            recency = 0.55
        elif days <= 180:
            recency = 0.25
        else:
            recency = 0.05
    else:
        recency = 0.2

    resp_rate = safe(sig.get("recruiter_response_rate"), 0.3)
    interview_rate = sig.get("interview_completion_rate")
    interview_rate = 0.5 if interview_rate is None or interview_rate < 0 else interview_rate
    offer_rate = sig.get("offer_acceptance_rate")
    offer_rate = 0.5 if offer_rate is None or offer_rate < 0 else offer_rate
    completeness = (sig.get("profile_completeness_score") or 50) / 100.0
    open_to_work = 1.0 if sig.get("open_to_work_flag") else 0.4
    verified = (
        (1 if sig.get("verified_email") else 0)
        + (1 if sig.get("verified_phone") else 0)
        + (1 if sig.get("linkedin_connected") else 0)
    ) / 3.0
    gh = sig.get("github_activity_score", -1)
    gh_score = 0.5 if gh is None or gh < 0 else min(gh / 100.0, 1.0)

    score = (
        0.28 * recency
        + 0.20 * resp_rate
        + 0.14 * interview_rate
        + 0.08 * offer_rate
        + 0.12 * completeness
        + 0.10 * open_to_work
        + 0.04 * verified
        + 0.04 * gh_score
    )
    return score


def experience_band_score(yoe):
    # Soft prior centered on 6-8y, gentle falloff — JD explicitly says the
    # 5-9y band is a guide, not a hard cutoff.
    center = 7.0
    if yoe is None:
        return 0.5
    diff = abs(yoe - center)
    return max(0.15, math.exp(-(diff ** 2) / (2 * 4.0 ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top_n", type=int, default=100)
    args = ap.parse_args()

    t0 = time.time()
    print(f"[1/5] Loading candidates from {args.candidates} ...", file=sys.stderr)
    cands = load_candidates(args.candidates)
    print(f"      Loaded {len(cands)} candidates in {time.time()-t0:.1f}s", file=sys.stderr)

    # ---- Build per-candidate narrative/tag text + rule-based sub-scores ----
    t1 = time.time()
    narratives, tags_list = [], []
    rows = []
    for c in cands:
        narrative, tags = build_text_fields(c)
        narratives.append(narrative)
        tags_list.append(tags)

        must_hits = skill_group_hits(narrative, tags, MUST_HAVE_TERMS)
        nice_hits = skill_group_hits(narrative, tags, NICE_TO_HAVE_TERMS)
        hp_flags = detect_honeypot(c)
        red_flags = detect_red_flags(c, narrative, tags)
        loc_score, notice_score = logistics_score(c)
        sig = c.get("redrob_signals", {})
        beh_score = behavioral_score(sig)
        yoe = c.get("profile", {}).get("years_of_experience")
        exp_score = experience_band_score(yoe)

        rows.append({
            "c": c,
            "must_hits": must_hits,
            "nice_hits": nice_hits,
            "hp_flags": hp_flags,
            "red_flags": red_flags,
            "loc_score": loc_score,
            "notice_score": notice_score,
            "beh_score": beh_score,
            "exp_score": exp_score,
        })
    print(f"[2/5] Rule-based features built in {time.time()-t1:.1f}s", file=sys.stderr)

    # ---- Semantic fit via TF-IDF (career narrative vs JD narrative) ----
    t2 = time.time()
    vectorizer = TfidfVectorizer(
        max_features=40000, ngram_range=(1, 2), sublinear_tf=True,
        stop_words="english", min_df=2,
    )
    corpus = narratives + [CORE_NARRATIVE_TEXT.lower()]
    tfidf = vectorizer.fit_transform(corpus)
    jd_vec = tfidf[-1]
    cand_mat = tfidf[:-1]
    # cosine similarity (rows already L2-normalized by TfidfVectorizer)
    sims = cand_mat.dot(jd_vec.T).toarray().ravel()
    print(f"[3/5] TF-IDF semantic fit computed in {time.time()-t2:.1f}s "
          f"(vocab={len(vectorizer.vocabulary_)})", file=sys.stderr)

    # ---- Composite scoring ----
    t3 = time.time()
    RED_FLAG_PENALTY = {
        "pure_research_only": 0.35,
        "consulting_only_career": 0.55,
        "cv_speech_robotics_no_nlp": 0.45,
        "architect_no_recent_code": 0.55,
        "title_chasing": 0.65,
        "langchain_only_shallow": 0.5,
    }

    results = []
    for i, r in enumerate(rows):
        c = r["c"]
        must_hits = r["must_hits"]
        nice_hits = r["nice_hits"]
        must_score = sum(must_hits.values()) / len(must_hits)
        nice_score = sum(nice_hits.values()) / len(nice_hits)

        semantic = float(sims[i])  # 0..~0.5 typically, TF-IDF cosine

        base = (
            0.32 * min(semantic * 2.2, 1.0)   # rescale TF-IDF cosine to ~0-1 usable range
            + 0.28 * must_score
            + 0.08 * nice_score
            + 0.10 * r["exp_score"]
            + 0.12 * r["beh_score"]
            + 0.08 * r["loc_score"]
            + 0.02 * r["notice_score"]
        )

        penalty_mult = 1.0
        for f in r["red_flags"]:
            penalty_mult *= RED_FLAG_PENALTY.get(f, 0.7)

        is_honeypot = len(r["hp_flags"]) >= 1
        if is_honeypot:
            final = base * 0.02  # effectively force to bottom / tier 0
        else:
            final = base * penalty_mult

        results.append({
            "candidate_id": c["candidate_id"],
            "score": final,
            "semantic": semantic,
            "must_score": must_score,
            "nice_score": nice_score,
            "beh_score": r["beh_score"],
            "loc_score": r["loc_score"],
            "notice_score": r["notice_score"],
            "exp_score": r["exp_score"],
            "red_flags": r["red_flags"],
            "hp_flags": r["hp_flags"],
            "c": c,
        })

    # Round to the precision we actually write (4dp) BEFORE sorting, so that
    # scores that render as equal in the CSV are also tie-broken consistently.
    for r in results:
        r["score"] = round(r["score"], 4)
    results.sort(key=lambda x: (-x["score"], x["candidate_id"]))
    print(f"[4/5] Composite scoring + sort done in {time.time()-t3:.1f}s", file=sys.stderr)

    # ---- Reasoning generation (grounded in the same evidence used to score) ----
    t4 = time.time()
    top = results[: args.top_n]

    def make_reasoning(r):
        c = r["c"]
        p = c.get("profile", {})
        sig = c.get("redrob_signals", {})
        yoe = p.get("years_of_experience")
        title = p.get("current_title", "")
        company = p.get("current_company", "")
        bits = []
        bits.append(f"{title} ({yoe}y exp) at {company}.")

        strong_groups = [g for g, v in r_must_lookup(r).items() if v >= 1.0]
        if strong_groups:
            bits.append("Hands-on evidence of: " + ", ".join(strong_groups).replace("_", " ") + ".")

        if r["red_flags"]:
            bits.append("Concerns: " + ", ".join(f.replace("_", " ") for f in r["red_flags"]) + ".")

        loc = p.get("location", "unknown location")
        notice = sig.get("notice_period_days")
        resp = sig.get("recruiter_response_rate")
        bits.append(f"Based in {loc}, notice period {notice}d, recruiter response rate {resp}.")

        if not r["red_flags"] and r["must_score"] >= 0.6:
            bits.append("Strong overall fit against core JD requirements.")
        elif r["must_score"] < 0.3:
            bits.append("Limited direct evidence of core retrieval/ranking requirements; included on adjacent strength.")

        return " ".join(bits)

    # need must_hits back per row; recompute mapping quickly by index
    idx_lookup = {rw["c"]["candidate_id"]: rw for rw in rows}

    def r_must_lookup(r):
        return idx_lookup[r["candidate_id"]]["must_hits"]

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, r in enumerate(top, start=1):
            reasoning = make_reasoning(r)
            writer.writerow([r["candidate_id"], rank, f"{r['score']:.4f}", reasoning])

    print(f"[5/5] Reasoning + CSV write done in {time.time()-t4:.1f}s", file=sys.stderr)
    honeypots_in_top = sum(1 for r in top if len(r["hp_flags"]) >= 1)
    print(f"\nDone in {time.time()-t0:.1f}s total. Wrote {len(top)} rows to {args.out}", file=sys.stderr)
    print(f"Honeypots in top {args.top_n}: {honeypots_in_top}", file=sys.stderr)


if __name__ == "__main__":
    main()
