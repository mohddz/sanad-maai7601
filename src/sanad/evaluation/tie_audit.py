"""Post hoc exact expectation over ID-control ties; no retrieval rerun."""

import argparse
import json
from collections import defaultdict
from math import comb
from pathlib import Path
from statistics import mean

from sanad.evaluation.pilot import PilotLabels
from sanad.evaluation.stress import _ids, score_stress
from sanad.public import PublicBundle
from sanad.retrieval import REVIEW_BUDGET, Run


def first_gold_bucket(n: int, g: int, offset: int = 0) -> dict:
    """First gold lies in a uniformly permuted tied bucket after offset negatives."""
    if n < 1 or not 1 <= g <= n or offset < 0:
        raise ValueError("Invalid bucket or preceding-negative count")
    rr = hit = 0.0
    for j in range(1, min(n, REVIEW_BUDGET - offset) + 1):
        probability = comb(n - j, g - 1) / comb(n, g) if n - j >= g - 1 else 0.0
        hit += probability
        rr += probability / (offset + j)
    return {"expected_mrr_at_5": rr, "expected_hit_at_5": hit}


def analyze_ties(public: PublicBundle, labels: PilotLabels, run: Run, metadata: dict) -> dict:
    scored = score_stress(public, labels, run, metadata)
    queries = {q.query_id: q for q in public.queries}
    cases = {c.case_id: c.passages for c in public.cases}
    gold = defaultdict(set)
    for item in labels.items:
        if item.label == "sufficient":
            gold[item.query_id].add(item.passage_id)
    rows = []
    for item in scored["queries"]:
        q = queries[item["query_id"]]
        passages, sufficient = cases[q.case_id], gold[q.query_id]
        scores = {p.passage_id: len(_ids(q.text) & _ids(p.text)) for p in passages}
        first_score = max(scores[pid] for pid in sufficient)
        bucket = {pid for pid, score in scores.items() if score == first_score}
        offset = sum(score > first_score for score in scores.values())
        rows.append(
            {
                "query_id": q.query_id,
                "case_id": q.case_id,
                "wording": item["wording"],
                "bucket_size": len(bucket),
                "gold_in_bucket": len(bucket & sufficient),
                "higher_score_negatives": offset,
                "opaque_first_is_sufficient": min(scores) in sufficient,
                **first_gold_bucket(len(bucket), len(bucket & sufficient), offset),
            }
        )
    summary = []
    for wording in sorted({r["wording"] for r in rows}):
        group = [r for r in rows if r["wording"] == wording]
        summary.append(
            {
                "wording": wording,
                "n": len(group),
                "opaque_gold_first_count": sum(r["opaque_first_is_sufficient"] for r in group),
                "id_random_tie_expected_mrr_at_5": mean(r["expected_mrr_at_5"] for r in group),
                "id_random_tie_expected_hit_at_5": mean(r["expected_hit_at_5"] for r in group),
            }
        )
    return {
        "status": "Post hoc exact tie expectation, not a new ranker run or primary result",
        "public_digest": public.digest(),
        "definition": (
            "Hold identifier-overlap scores fixed; uniformly permute within each tied score group"
        ),
        "interpretation": (
            "Identifier and opaque-order controls share a tie-breaker and are not independent. "
            "This calculation does not replace frozen deterministic rankings "
            "or validate ID randomness."
        ),
        "summary": summary,
        "queries": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("public", "labels", "rankings", "metadata", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = analyze_ties(
        PublicBundle.model_validate_json(args.public.read_bytes()),
        PilotLabels.model_validate_json(args.labels.read_bytes()),
        Run.model_validate_json(args.rankings.read_bytes()),
        json.loads(args.metadata.read_text()),
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
