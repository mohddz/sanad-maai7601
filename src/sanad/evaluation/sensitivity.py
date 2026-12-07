"""Post-hoc BM25 length-normalization sensitivity, not a retuned experiment.

The original k1, TOKEN tokenizer and opaque-ID tie-breaker remain unchanged.
For b=0 only, this wrapper replaces the index's per-document normalization with
constant k1. It does not modify the BM25 class or frozen settings/results.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sanad.benchmark import GoldBundle
from sanad.evaluation.diagnostics import diagnose
from sanad.evaluation.retrieval import score_run
from sanad.public import PublicBundle
from sanad.retrieval import BM25, BM25_B, BM25_K1, REVIEW_BUDGET, RankedPassage, Ranking, Run


def sensitivity_run(public: PublicBundle, b: float) -> Run:
    """Rank with existing BM25, optionally disabling its length normalization."""
    if b not in (BM25_B, 0.0):
        raise ValueError("Only original b=0.75 and sensitivity b=0 are supported")
    cases = {case.case_id: case for case in public.cases}
    indexes = {case.case_id: BM25(case.passages) for case in public.cases}
    if b == 0:
        for case_id, index in indexes.items():
            index.norm = [BM25_K1] * len(cases[case_id].passages)
    rankings = []
    for query in public.queries:
        passages = cases[query.case_id].passages
        scores = indexes[query.case_id].score(query.text)
        order = sorted(range(len(passages)), key=lambda i: (-scores[i], passages[i].passage_id))
        rankings.append(
            Ranking(
                query_id=query.query_id,
                method="bm25",
                passages=[
                    RankedPassage(passage_id=passages[i].passage_id, score=scores[i])
                    for i in order[:REVIEW_BUDGET]
                ],
            )
        )
    return Run(
        public_digest=public.digest(),
        settings={
            "bm25": {"k1": BM25_K1, "b": b},
            "review_budget": REVIEW_BUDGET,
            "tie_breaker": "passage_id ascending",
            "status": "post_hoc_sensitivity",
        },
        rankings=rankings,
    )


def analyze_sensitivity(public: PublicBundle, gold: GoldBundle) -> dict:
    """Validate all joins and return aggregates, never per-query rankings or text."""
    # Reuse the diagnostics' strict digest, unique query/label, case and gold-ID
    # validation. Its aggregate lengths are also useful context for this analysis.
    diagnostic = diagnose(public, gold)
    results = []
    for b in (BM25_B, 0.0):
        metrics = score_run(sensitivity_run(public, b), gold)
        results.append(
            {
                "k1": BM25_K1,
                "b": b,
                "summary": metrics["summary"],
                "no_evidence_queries": metrics["no_evidence_queries"],
            }
        )
    return {
        "analysis": "post_hoc_bm25_length_normalization_sensitivity",
        "status": (
            "Descriptive post-hoc sensitivity only; not retuning, a new held-out test, "
            "or a replacement freeze."
        ),
        "dataset": gold.version,
        "split": gold.split,
        "public_digest": public.digest(),
        "review_budget": REVIEW_BUDGET,
        "tie_breaker": "passage_id ascending",
        "tokenizer": "Existing TOKEN on casefolded text",
        "implementation": (
            "Original BM25 class; b=0 sets index.norm to constant k1 per "
            "passage, leaving k1, IDF, tokenization and ties unchanged."
        ),
        "results": results,
        "passage_token_lengths": diagnostic["passage_token_lengths"],
        "cases": diagnostic["cases"],
        "interpretation": (
            "Any change diagnoses sensitivity to length normalization; "
            "it does not validate the benchmark or establish generalization."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("public", "gold", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    public = PublicBundle.model_validate_json(args.public.read_text(encoding="utf-8"))
    gold = GoldBundle.model_validate_json(args.gold.read_text(encoding="utf-8"))
    output = analyze_sensitivity(public, gold)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
