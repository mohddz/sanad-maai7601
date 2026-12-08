"""Post hoc component comparisons from saved external per-query metrics only.

No retrieval, inference, relevance labeling, or ranker selection is performed.
Run with ``python -m sanad.evaluation.component_audit --metrics metrics.json --out audit.json``.
"""

from __future__ import annotations

import argparse
import json
from math import isclose, isfinite
from pathlib import Path

import numpy as np

METHODS = ("bm25", "bge", "hybrid")
CONTROLS = {"descending_token_length", "ascending_document_id", "uniform_random_expected"}
PAIRS = (("hybrid", "bm25"), ("bge", "bm25"), ("hybrid", "bge"))
REVIEW_BUDGET = 5
BOOTSTRAP_SEED = 7601
BOOTSTRAP_RESAMPLES = 10_000


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _number_matches(value: object, expected: float, name: str) -> None:
    if (
        type(value) not in (int, float)
        or not isfinite(value)
        or not isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12)
    ):
        raise ValueError(f"{name} is inconsistent with saved first-relevant rank")


def _validated_rows(metrics: dict) -> tuple[dict, list[str], list[str]]:
    if type(metrics.get("review_budget")) is not int or metrics["review_budget"] != 5:
        raise ValueError("review_budget must be 5")
    _integer(metrics.get("documents"), "documents", minimum=1)
    raw_rows = metrics.get("queries")
    if not isinstance(raw_rows, list):
        raise ValueError("queries must be a list")
    rows = {}
    for row in raw_rows:
        if not isinstance(row, dict):
            raise ValueError("Each query row must be an object")
        method = row.get("method")
        if not isinstance(method, str) or method not in (*METHODS, *CONTROLS):
            raise ValueError("Unknown method in query rows")
        if method in CONTROLS:
            continue
        query_id = row.get("query_id")
        if not isinstance(query_id, str) or not query_id or query_id.strip() != query_id:
            raise ValueError("query_id must be nonempty text without surrounding whitespace")
        group = rows.setdefault(query_id, {})
        if method in group:
            raise ValueError("Duplicate method/query row")
        if type(row.get("eligible")) is not bool:
            raise ValueError("eligible must be a boolean")
        if group and row["eligible"] != next(iter(group.values()))["eligible"]:
            raise ValueError("Query eligibility differs across methods")
        fields = ("first_relevant_rank", "rr_at_5", "hit_at_5")
        if any(field not in row for field in fields):
            raise ValueError("Query row lacks rank, reciprocal-rank, or hit fields")
        rank = row["first_relevant_rank"]
        if not row["eligible"]:
            if any(row[field] is not None for field in fields):
                raise ValueError("Ineligible query rank, rr, and hit must be null")
        else:
            if rank is not None and (type(rank) is not int or not 1 <= rank <= 5):
                raise ValueError("first_relevant_rank must be null or an integer in 1..5")
            _number_matches(row["rr_at_5"], 0.0 if rank is None else 1 / rank, "rr_at_5")
            _number_matches(row["hit_at_5"], float(rank is not None), "hit_at_5")
        group[method] = row
    if any(set(group) != set(METHODS) for group in rows.values()):
        raise ValueError("All three methods must cover every query exactly once")
    query_ids = list(rows)
    eligible = [query_id for query_id in query_ids if rows[query_id]["bm25"]["eligible"]]
    if not eligible:
        raise ValueError("At least one eligible query is required")
    if _integer(metrics.get("inference_claims"), "inference_claims") != len(query_ids):
        raise ValueError("inference_claims disagrees with query coverage")
    if _integer(metrics.get("scored_claims"), "scored_claims") != len(eligible):
        raise ValueError("scored_claims disagrees with eligible queries")
    excluded = metrics.get("excluded_no_evidence")
    expected_excluded = sorted(set(query_ids) - set(eligible))
    if excluded != expected_excluded:
        raise ValueError("excluded_no_evidence disagrees with ineligible queries")
    summary = metrics.get("summary")
    if not isinstance(summary, list):
        raise ValueError("summary must be a list")
    summaries = {}
    for row in summary:
        if not isinstance(row, dict) or row.get("method") not in (*METHODS, *CONTROLS):
            raise ValueError("Unknown method in summary")
        method = row["method"]
        if method in CONTROLS:
            continue
        if method in summaries:
            raise ValueError("Duplicate method in summary")
        if _integer(row.get("n"), "summary n") != len(eligible):
            raise ValueError("summary n disagrees with eligible queries")
        summaries[method] = row
    if set(summaries) != set(METHODS):
        raise ValueError("Summary must cover all three methods")
    return rows, query_ids, eligible


def audit_components(metrics: dict) -> dict:
    """Describe frozen BM25/BGE/fusion results without changing their judgments.

    Query order is the first occurrence in the saved main-method rows. Every
    bootstrap replicate resamples paired query differences in that order.
    """
    rows, query_ids, eligible = _validated_rows(metrics)
    n = len(eligible)
    paired = []
    for left, right in PAIRS:
        differences = np.asarray(
            [rows[q][left]["rr_at_5"] - rows[q][right]["rr_at_5"] for q in eligible],
            dtype=float,
        )
        bootstrap = np.random.default_rng(BOOTSTRAP_SEED).choice(
            differences, size=(BOOTSTRAP_RESAMPLES, n), replace=True
        )
        rescued = [
            q
            for q in eligible
            if rows[q][left]["hit_at_5"] == 1 and rows[q][right]["hit_at_5"] == 0
        ]
        dropped = [
            q
            for q in eligible
            if rows[q][left]["hit_at_5"] == 0 and rows[q][right]["hit_at_5"] == 1
        ]
        paired.append(
            {
                "left": left,
                "right": right,
                "comparison": f"{left} minus {right}",
                "n": n,
                "mean_mrr_delta": float(differences.mean()),
                "wins": int((differences > 0).sum()),
                "losses": int((differences < 0).sum()),
                "ties": int((differences == 0).sum()),
                "bootstrap_95_percentile_interval": np.quantile(
                    bootstrap.mean(axis=1), [0.025, 0.975]
                ).tolist(),
                "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                "rescued_hit_count": len(rescued),
                "rescued_query_ids": rescued,
                "dropped_hit_count": len(dropped),
                "dropped_query_ids": dropped,
            }
        )
    methods = []
    for method in METHODS:
        ranks = [rows[q][method]["first_relevant_rank"] for q in eligible]
        counts = {str(rank): ranks.count(rank) for rank in range(1, REVIEW_BUDGET + 1)}
        counts["miss"] = ranks.count(None)
        methods.append(
            {
                "method": method,
                "n": n,
                "first_hit_rank_counts": counts,
                "cumulative_hit_at_budget": [
                    {
                        "budget": budget,
                        "hits": sum(rank is not None and rank <= budget for rank in ranks),
                        "rate": sum(rank is not None and rank <= budget for rank in ranks) / n,
                    }
                    for budget in range(1, REVIEW_BUDGET + 1)
                ],
                "mean_capped_inspected_passages": sum(
                    REVIEW_BUDGET if rank is None else min(rank, REVIEW_BUDGET) for rank in ranks
                )
                / n,
            }
        )
    all_miss = [q for q in eligible if all(rows[q][method]["hit_at_5"] == 0 for method in METHODS)]
    return {
        "status": "POST HOC descriptive saved-ranking analysis",
        "interpretation": {
            "scope": "No new inference, labels, ranker settings, or rankings; no model selection",
            "bootstrap": (
                "Paired percentile bootstrap over evidence-positive queries; conditional on this "
                "query sample, fixed corpus, and source judgments. Related claims and incomplete "
                "gold evidence are not modeled; no multiplicity adjustment across comparisons."
            ),
            "inspection_cost": (
                "Equal-per-passage-cost diagnostic: inspect until the first annotated relevant "
                "passage or the five-passage budget; a miss costs five. "
                "This is not human time saved."
            ),
        },
        "source": {
            "dataset": metrics.get("dataset"),
            "public_digest": metrics.get("public_digest"),
            "documents": metrics["documents"],
            "review_budget": REVIEW_BUDGET,
            "inference_claims": len(query_ids),
            "scored_claims": n,
            "excluded_no_evidence": metrics["excluded_no_evidence"],
            "query_order": query_ids,
            "eligible_query_ids": eligible,
        },
        "paired": paired,
        "methods": methods,
        "error_overlap": {"all_three_miss_count": len(all_miss), "all_three_miss_ids": all_miss},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit_components(json.loads(args.metrics.read_text(encoding="utf-8")))
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
