"""AI-only exploratory development pilot scoring; no confirmatory claims.

Every public query-passage pair must be adjudicated once. A single ambiguous
pair excludes the whole question. Questions with no sufficient passages are
qualitative-only and never enter answerable retrieval metrics.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from sanad.evaluation.diagnostics import expected_random
from sanad.public import PublicBundle
from sanad.retrieval import METHODS, REVIEW_BUDGET, TOKEN, Run

OPERATIONAL_ID = re.compile(r"(?<!\w)[a-z]+\d+(?!\w)", re.IGNORECASE)


class PairJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query_id: str
    case_id: str
    passage_id: str
    label: Literal["sufficient", "insufficient", "ambiguous"]
    rationale: str = ""


class PilotLabels(BaseModel):
    model_config = ConfigDict(extra="forbid")
    public_digest: str
    items: list[PairJudgment]
    metadata: dict = Field(default_factory=dict)


def score_pilot(public: PublicBundle, labels: PilotLabels, run: Run) -> dict:
    """Score fixed saved rankings and query-blind/identifier shortcut controls."""
    digest = public.digest()
    if labels.public_digest != digest or run.public_digest != digest:
        raise ValueError("Pilot public data, labels and rankings must share a digest")
    cases = {case.case_id: case.passages for case in public.cases}
    queries = {query.query_id: query for query in public.queries}
    expected_pairs = {
        (query.query_id, query.case_id, passage.passage_id)
        for query in public.queries
        for passage in cases[query.case_id]
    }
    observed_pairs = [(item.query_id, item.case_id, item.passage_id) for item in labels.items]
    if len(observed_pairs) != len(set(observed_pairs)) or set(observed_pairs) != expected_pairs:
        raise ValueError("Every public query-passage pair must be adjudicated exactly once")
    by_query: dict[str, list[PairJudgment]] = defaultdict(list)
    for item in labels.items:
        by_query[item.query_id].append(item)

    ranked: dict[tuple[str, str], list[str]] = {}
    for row in run.rankings:
        key = row.method, row.query_id
        if key in ranked or row.query_id not in queries:
            raise ValueError("Duplicate or foreign ranking query")
        candidate_ids = {p.passage_id for p in cases[queries[row.query_id].case_id]}
        ids = [p.passage_id for p in row.passages]
        if len(ids) != len(set(ids)) or len(ids) > REVIEW_BUDGET or not set(ids) <= candidate_ids:
            raise ValueError("Rankings must contain at most five distinct case-local passage IDs")
        if len(ids) != min(REVIEW_BUDGET, len(candidate_ids)):
            raise ValueError("Pilot rankings must fill the available review budget")
        ranked[key] = ids
    if set(ranked) != {(method, query_id) for method in METHODS for query_id in queries}:
        raise ValueError("BM25, BGE and hybrid must rank every pilot query exactly once")

    scores: dict[str, list[dict]] = defaultdict(list)
    per_query = []
    exclusion_counts = Counter()
    for query in public.queries:
        judgments = by_query[query.query_id]
        if any(item.label == "ambiguous" for item in judgments):
            exclusion_counts["ambiguous_questions"] += 1
            continue
        sufficient = {item.passage_id for item in judgments if item.label == "sufficient"}
        if not sufficient:
            exclusion_counts["no_positive_questions"] += 1
            continue
        passages = cases[query.case_id]
        lengths = {p.passage_id: len(TOKEN.findall(p.text.casefold())) for p in passages}
        query_ids = set(OPERATIONAL_ID.findall(query.text.casefold()))
        id_overlap = {
            p.passage_id: len(query_ids & set(OPERATIONAL_ID.findall(p.text.casefold())))
            for p in passages
        }
        orders = {method: ranked[method, query.query_id] for method in METHODS}
        orders.update(
            {
                "descending_token_length": sorted(lengths, key=lambda pid: (-lengths[pid], pid)),
                "ascending_token_length": sorted(lengths, key=lambda pid: (lengths[pid], pid)),
                "operational_id_overlap": sorted(
                    id_overlap, key=lambda pid: (-id_overlap[pid], pid)
                ),
                "opaque_id_order": sorted(lengths),
            }
        )
        ranks = {}
        for method, order in orders.items():
            rank = next(
                (i for i, pid in enumerate(order[:REVIEW_BUDGET], 1) if pid in sufficient), None
            )
            metrics = {"mrr_at_5": 1 / rank if rank else 0.0, "hit_at_5": float(rank is not None)}
            scores[method].append(metrics)
            ranks[method] = rank
        scores["uniform_random_expected"].append(expected_random(len(passages), len(sufficient)))
        per_query.append(
            {
                "query_id": query.query_id,
                "case_id": query.case_id,
                "candidate_count": len(passages),
                "sufficient_count": len(sufficient),
                "first_sufficient_rank": ranks,
            }
        )
    methods = (
        *METHODS,
        "descending_token_length",
        "ascending_token_length",
        "operational_id_overlap",
        "opaque_id_order",
        "uniform_random_expected",
    )
    return {
        "analysis": "ai_only_exploratory_development_pilot",
        "status": "Exploratory development evidence only; no primary or confirmatory claims.",
        "public_digest": digest,
        "review_budget": REVIEW_BUDGET,
        "label_source": "AI-only adjudication; not independent human validation",
        "counts": {
            "questions": len(queries),
            "pairs": len(labels.items),
            "answerable_questions": len(per_query),
            "ambiguous_questions": exclusion_counts["ambiguous_questions"],
            "no_positive_questions": exclusion_counts["no_positive_questions"],
        },
        "exclusion_policy": (
            "Ambiguity excludes whole question first; zero-positive remainder qualitative only"
        ),
        "controls": {
            "length": "Existing TOKEN regex match counts; ascending opaque ID breaks ties",
            "operational_ids": (
                "Case-insensitive letter+digits tokens; distinct query/passage ID overlap"
            ),
            "random": (
                "Exact uniform permutation expectation; supports multiple sufficient passages"
            ),
        },
        "summary": [
            {
                "method": method,
                "n": len(scores[method]),
                "mrr_at_5": mean(row["mrr_at_5"] for row in scores[method])
                if scores[method]
                else None,
                "hit_at_5": mean(row["hit_at_5"] for row in scores[method])
                if scores[method]
                else None,
            }
            for method in methods
        ],
        "queries": per_query,
        "uncertainty": "No confidence intervals: this is a tiny exploratory development pilot.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("public", "labels", "rankings", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    public = PublicBundle.model_validate_json(args.public.read_text(encoding="utf-8"))
    labels = PilotLabels.model_validate_json(args.labels.read_text(encoding="utf-8"))
    run = Run.model_validate_json(args.rankings.read_text(encoding="utf-8"))
    output = score_pilot(public, labels, run)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
