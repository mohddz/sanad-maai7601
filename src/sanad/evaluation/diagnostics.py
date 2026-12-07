"""Post-hoc query-blind shortcut diagnostics; emits aggregate numbers only.

The descending-length control uses the existing lexical tokenizer and does not
read query text. Uniform-random expectations are exact combinatorial expectations,
not sampled runs. Neither control is a preregistered primary experiment.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from math import comb
from pathlib import Path
from statistics import mean

from sanad.benchmark import GoldBundle
from sanad.public import PublicBundle
from sanad.retrieval import REVIEW_BUDGET, TOKEN


def expected_random(n: int, sufficient: int, budget: int = REVIEW_BUDGET) -> dict[str, float]:
    """Expected MRR/Hit under a uniformly random permutation of n candidates.

    P(first sufficient rank=r) = C(n-r, sufficient-1) / C(n, sufficient).
    This counts all possible sets of sufficient positions, including multiple gold.
    """
    if n < 1 or not 0 <= sufficient <= n or budget < 1:
        raise ValueError("Invalid candidate count, sufficient count or review budget")
    if sufficient == 0:
        return {"mrr_at_5": 0.0, "hit_at_5": 0.0}
    denominator = comb(n, sufficient)
    rr = Fraction(0)
    hit = Fraction(0)
    for rank in range(1, min(n, budget) + 1):
        ways = comb(n - rank, sufficient - 1) if n - rank >= sufficient - 1 else 0
        probability = Fraction(ways, denominator)
        hit += probability
        rr += probability / rank
    return {"mrr_at_5": float(rr), "hit_at_5": float(hit)}


def _stats(values: list[int]) -> dict:
    return {
        "n": len(values),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "mean": mean(values) if values else None,
    }


def diagnose(public: PublicBundle, gold: GoldBundle) -> dict:
    """Validate joins then calculate aggregate post-hoc controls without text output."""
    if public.digest() != gold.public_digest:
        raise ValueError("Public data and judgments have different digests")
    queries = {query.query_id: query for query in public.queries}
    labels = {label.query_id: label for label in gold.judgments}
    if len(labels) != len(gold.judgments) or set(labels) != set(queries):
        raise ValueError("Judgments must match every public query exactly once")
    cases = {case.case_id: case for case in public.cases}
    lengths = {
        case.case_id: {p.passage_id: len(TOKEN.findall(p.text.casefold())) for p in case.passages}
        for case in public.cases
    }
    case_gold: dict[str, set[str]] = defaultdict(set)
    case_answerability: dict[str, set[bool]] = defaultdict(set)
    for query_id, label in labels.items():
        if label.case_id != queries[query_id].case_id:
            raise ValueError("Judgment case does not match its public query")
        if len(label.sufficient) != len(set(label.sufficient)):
            raise ValueError("Duplicate sufficient passage IDs")
        if not set(label.sufficient) <= set(lengths[label.case_id]):
            raise ValueError("Sufficient passage IDs must belong to the query's case")
        case_gold[label.case_id].update(label.sufficient)
        case_answerability[label.case_id].add(bool(label.sufficient))

    rows: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    excluded: dict[str, int] = defaultdict(int)
    for label in labels.values():
        if not label.sufficient:
            excluded[label.wording] += 1
            continue
        candidate_lengths = lengths[label.case_id]
        order = sorted(candidate_lengths, key=lambda pid: (-candidate_lengths[pid], pid))
        first = next(i for i, pid in enumerate(order, 1) if pid in label.sufficient)
        rr = 1 / first if first <= REVIEW_BUDGET else 0.0
        rows["descending_token_length", label.wording].append(
            {"mrr_at_5": rr, "hit_at_5": float(first <= REVIEW_BUDGET)}
        )
        rows["uniform_random_expected", label.wording].append(
            expected_random(len(candidate_lengths), len(label.sufficient))
        )

    unique_longest_gold = 0
    answerable_cases = 0
    sufficient_lengths: list[int] = []
    insufficient_lengths: list[int] = []
    for case_id in cases:
        candidate_lengths = lengths[case_id]
        sufficient_ids = case_gold[case_id]
        for pid, length in candidate_lengths.items():
            (sufficient_lengths if pid in sufficient_ids else insufficient_lengths).append(length)
        if sufficient_ids:
            answerable_cases += 1
            longest = [
                pid
                for pid, size in candidate_lengths.items()
                if size == max(candidate_lengths.values())
            ]
            unique_longest_gold += len(longest) == 1 and longest[0] in sufficient_ids
    return {
        "analysis": "post_hoc_query_blind_shortcut_diagnostics",
        "status": "Post hoc; descriptive controls, not preregistered primary results.",
        "dataset": gold.version,
        "split": gold.split,
        "public_digest": gold.public_digest,
        "review_budget": REVIEW_BUDGET,
        "length_unit": "Existing TOKEN regex matches on casefolded passage text",
        "tie_breaker": "passage_id ascending",
        "random_definition": "Uniform random permutation; exact first-gold-rank expectation",
        "summary": [
            {
                "method": method,
                "wording": wording,
                "n": len(scores),
                "mrr_at_5": mean(score["mrr_at_5"] for score in scores),
                "hit_at_5": mean(score["hit_at_5"] for score in scores),
            }
            for (method, wording), scores in sorted(rows.items())
        ],
        "excluded_no_evidence_queries": dict(sorted(excluded.items())),
        "cases": {
            "total": len(cases),
            "answerable": answerable_cases,
            "no_evidence": len(cases) - answerable_cases,
            "unique_longest_is_sufficient": unique_longest_gold,
            "grouping": "Public case; gold IDs unioned across its question variants",
            "mixed_answerability_cases": sum(
                len(states) > 1 for states in case_answerability.values()
            ),
        },
        "passage_token_lengths": {
            "sufficient": _stats(sufficient_lengths),
            "insufficient": _stats(insufficient_lengths),
            "grouping": "Each passage once per public case; gold union across question variants",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    public = PublicBundle.model_validate_json(args.public.read_text(encoding="utf-8"))
    gold = GoldBundle.model_validate_json(args.gold.read_text(encoding="utf-8"))
    output = diagnose(public, gold)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
