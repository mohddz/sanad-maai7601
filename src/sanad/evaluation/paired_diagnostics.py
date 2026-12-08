"""Post hoc checks of residual length cues and question-specific support preference.

These diagnostics use saved rankings. They neither change the original endpoints
nor fit a new retriever. Top-five truncation yields explicit unresolved cases.
"""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

from sanad.evaluation.paired_flood import Adjudication, expected_tied
from sanad.public import PublicBundle
from sanad.retrieval import METHODS, TOKEN, Run


def preference(own_rank: int | None, other_rank: int | None) -> bool | None:
    """None means both supports are outside the saved five, so their order is unknown."""
    if own_rank is None and other_rank is None:
        return None
    return own_rank is not None and (other_rank is None or own_rank < other_rank)


def pair_state(states: list[bool | None]) -> str:
    if False in states:
        return "not_both"
    return "unresolved" if None in states else "both_preferred"


def diagnose(public: PublicBundle, labels: Adjudication, run: Run, public_sha256: str) -> dict:
    if labels.public_sha256 != public_sha256 or run.public_digest != public.digest():
        raise ValueError("Public input identity mismatch")
    cases = {c.case_id: c for c in public.cases}
    queries = {q.query_id: q for q in public.queries}
    by_case = defaultdict(list)
    seen_labels = set()
    seen_queries = set()
    for d in labels.decisions:
        if d.decision_id in seen_labels or d.case_id not in cases:
            raise ValueError("Duplicate or unknown adjudicated decision")
        seen_labels.add(d.decision_id)
        if not set(d.sufficient_ids) <= {p.passage_id for p in cases[d.case_id].passages}:
            raise ValueError("Support outside case")
        for style in ("ordinary", "operational"):
            qid = getattr(d, style + "_query_id")
            if qid in seen_queries or qid not in queries or queries[qid].case_id != d.case_id:
                raise ValueError("Decision/query mapping mismatch")
            seen_queries.add(qid)
        if d.status == "answerable":
            by_case[d.case_id].append(d)
    if seen_queries != queries.keys():
        raise ValueError("Labels must cover every public query")
    complete = {cid: ds for cid, ds in by_case.items() if len(ds) == 2}
    if any(len(ds) > 2 for ds in by_case.values()) or not complete:
        raise ValueError("Requires complete two-decision incidents")
    orders = {}
    for row in run.rankings:
        key = row.query_id, row.method
        if key in orders or row.query_id not in queries:
            raise ValueError("Duplicate or unknown ranking")
        valid = {p.passage_id for p in cases[queries[row.query_id].case_id].passages}
        order = [p.passage_id for p in row.passages]
        if (
            len(order) != min(5, len(valid))
            or len(set(order)) != len(order)
            or not set(order) <= valid
        ):
            raise ValueError("Invalid saved top-five ranking")
        orders[key] = order
    if set(orders) != {(q, m) for q in queries for m in METHODS}:
        raise ValueError("Missing query/method rankings")
    lengths, length_rows, pair_rows = [], [], []
    for cid, ds in complete.items():
        if set(ds[0].sufficient_ids) & set(ds[1].sufficient_ids):
            raise ValueError("Paired support sets must be disjoint")
        counts = {p.passage_id: len(TOKEN.findall(p.text)) for p in cases[cid].passages}
        maximum = max(counts.values())
        longest = [pid for pid, n in counts.items() if n == maximum]
        gold_union = set(ds[0].sufficient_ids) | set(ds[1].sufficient_ids)
        lengths.append(
            {
                "case_id": cid,
                "longest_ids": longest,
                "uniquely_longest": len(longest) == 1,
                "longest_insufficient_for_both": not (set(longest) & gold_union),
            }
        )
        # Public-text-only heuristic: send the maximum-length tier last; rank all
        # remaining passages by decreasing length, without using labels or query.
        scores = {pid: n if n < maximum else -1 for pid, n in counts.items()}
        for d in ds:
            length_rows.append(
                {
                    "case_id": cid,
                    "decision_id": d.decision_id,
                    **expected_tied(scores, set(d.sufficient_ids)),
                }
            )
        for style in ("ordinary", "operational"):
            for method in METHODS:
                details = []
                for own, other in ((ds[0], ds[1]), (ds[1], ds[0])):
                    qid = getattr(own, style + "_query_id")
                    order = orders[qid, method]
                    own_rank = next(
                        (i for i, pid in enumerate(order, 1) if pid in own.sufficient_ids), None
                    )
                    other_rank = next(
                        (i for i, pid in enumerate(order, 1) if pid in other.sufficient_ids), None
                    )
                    details.append(
                        {
                            "query_id": qid,
                            "own_support_rank": own_rank,
                            "other_support_rank": other_rank,
                            "own_preferred": preference(own_rank, other_rank),
                        }
                    )
                pair_rows.append(
                    {
                        "case_id": cid,
                        "wording": style,
                        "method": method,
                        "state": pair_state([d["own_preferred"] for d in details]),
                        "queries": details,
                    }
                )
    summaries = []
    for style in ("ordinary", "operational"):
        for method in METHODS:
            group = [r for r in pair_rows if r["wording"] == style and r["method"] == method]
            counts = Counter(r["state"] for r in group)
            summaries.append(
                {
                    "wording": style,
                    "method": method,
                    "incidents": len(group),
                    **{k: counts[k] for k in ("both_preferred", "not_both", "unresolved")},
                    "certified_rate_lower_bound": counts["both_preferred"] / len(group),
                    "possible_rate_upper_bound": (counts["both_preferred"] + counts["unresolved"])
                    / len(group),
                }
            )
    return {
        "status": "Post hoc diagnostic after independent release review; not a new held-out run",
        "public_sha256": public_sha256,
        "public_digest": public.digest(),
        "cohort": {"complete_incidents": len(complete), "decision_tasks": 2 * len(complete)},
        "longest_last": {
            "rule": (
                "Move every maximum-token-length passage to the bottom; sort rest by decreasing "
                "token length; exact uniform expectation within ties."
            ),
            "token_regex": TOKEN.pattern,
            "unique_longest_insufficient_incidents": sum(
                r["uniquely_longest"] and r["longest_insufficient_for_both"] for r in lengths
            ),
            "expected_mrr_at_5": mean(r["expected_mrr_at_5"] for r in length_rows),
            "expected_hit_at_5": mean(r["expected_hit_at_5"] for r in length_rows),
            "both_first": 0,
            "both_supports_preferred": 0,
            "incidents": lengths,
            "decision_rows": length_rows,
        },
        "support_preference": {
            "definition": (
                "For each query, its known sufficient support precedes the other decision's "
                "known support. Both queries must satisfy this. This compares gold notes, "
                "not all distractors or first-citation accuracy."
            ),
            "truncation": (
                "Own support in top five with other absent certifies preference. Both absent "
                "is unresolved. One known failure makes the pair not_both, even if the other "
                "query is unresolved."
            ),
            "summary": summaries,
            "incidents": pair_rows,
        },
        "interpretation": (
            "A shared query-blind order cannot prefer both disjoint supports in their respective "
            "queries. Certified reversals diagnose question-specific outcome matching, not causal "
            "sufficiency or operational benefit. Post hoc endpoint, not the primary metric."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("public", "labels", "rankings", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    raw = args.public.read_bytes()
    result = diagnose(
        PublicBundle.model_validate_json(raw),
        Adjudication.model_validate_json(args.labels.read_bytes()),
        Run.model_validate_json(args.rankings.read_bytes()),
        sha256(raw).hexdigest(),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
