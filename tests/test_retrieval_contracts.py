"""Hand-calculated retrieval contracts using invented records, never benchmark text."""

from math import sqrt

import numpy as np
import pytest

from sanad.benchmark import GoldBundle, Judgment
from sanad.evaluation.retrieval import score_run
from sanad.public import Case, Passage, PublicBundle, Query
from sanad.retrieval import BGE_PREFIX, RankedPassage, Ranking, Run, rank_bundle


def test_fusion_uses_both_complete_orders_then_truncates_with_stable_ties():
    # No query token matches: BM25 order a..g. Dense order is g..a. RRF is
    # 1/(60+lexical rank) + 1/(60+dense rank). Thus a/g, b/f and c/e tie;
    # endpoints beat the centre. In particular g must survive lexical top-five pruning.
    passages = [Passage(passage_id=p, text=f"record {p}") for p in "gfedcba"]
    bundle = PublicBundle(
        cases=[Case(case_id="island", passages=passages)],
        queries=[Query(query_id="question", case_id="island", text="unmatched")],
    )
    values = {f"record {p}": (i + 1) / 10 for i, p in enumerate("abcdefg")}

    def encode(texts):
        return np.array(
            [
                [1.0, 0.0]
                if text == BGE_PREFIX + "unmatched"
                else [values[text], sqrt(1 - values[text] ** 2)]
                for text in texts
            ]
        )

    run = rank_bundle(bundle, encode=encode)
    rows = {row.method: row for row in run.rankings}
    assert [p.passage_id for p in rows["bm25"].passages] == list("abcde")
    assert [p.passage_id for p in rows["bge"].passages] == list("gfedc")
    assert [p.passage_id for p in rows["hybrid"].passages] == list("agbfc")
    expected = {
        "a": 1 / 61 + 1 / 67,
        "g": 1 / 67 + 1 / 61,
        "b": 1 / 62 + 1 / 66,
        "f": 1 / 66 + 1 / 62,
        "c": 1 / 63 + 1 / 65,
    }
    for passage in rows["hybrid"].passages:
        assert passage.score == pytest.approx(expected[passage.passage_id])
    # Input order cannot silently become a tie-breaker.
    reordered = bundle.model_copy(
        update={"cases": [Case(case_id="island", passages=list(reversed(passages)))]}
    )
    assert rank_bundle(reordered, encode=encode).rankings == run.rankings


def scoring_fixture():
    gold = GoldBundle(
        version="invented-contract-v1",
        split="dev",
        public_digest="synthetic-digest",
        judgments=[
            Judgment(
                query_id=q,
                case_id=q,
                incident=incident,
                wording=wording,
                scenario="invented",
                condition="invented",
                injected=True,
                activated=True,
                sufficient=sufficient,
            )
            for q, incident, wording, sufficient in [
                ("win", "i1", "paraphrase", ["e1", "e2"]),
                ("loss", "i2", "paraphrase", ["e1", "e2"]),
                ("miss", "i3", "paraphrase", ["e1"]),
                ("fifth", "i4", "paraphrase", ["e1"]),
                ("operational", "i1", "operational", ["e1"]),
                ("removed", "i1-removed", "paraphrase", []),
            ]
        ],
    )
    orders = {
        "bm25": {
            "win": ["x", "y", "e2", "e1"],
            "loss": ["e1"],
            "miss": ["x", "y"],
            "fifth": ["v", "w", "x", "y", "e1"],
            "operational": ["e1"],
            "removed": ["e1"],
        },
        "hybrid": {
            "win": ["e1", "e2"],
            "loss": ["x", "e2"],
            "miss": ["x"],
            "fifth": ["v", "w", "x", "y", "e1"],
            "operational": ["v", "w", "x", "y", "e1"],
            "removed": ["e1"],
        },
    }
    run = Run(
        public_digest=gold.public_digest,
        settings={},
        rankings=[
            Ranking(
                query_id=q,
                method=method,
                passages=[RankedPassage(passage_id=p, score=0) for p in ids],
            )
            for method, queries in orders.items()
            for q, ids in queries.items()
        ],
    )
    return run, gold


def test_scoring_alternative_evidence_cutoff_missing_evidence_and_paired_incidents():
    run, gold = scoring_fixture()
    result = score_run(run, gold)
    summaries = {(row["method"], row["wording"]): row for row in result["summary"]}
    assert summaries["bm25", "paraphrase"]["n"] == 4
    assert summaries["bm25", "paraphrase"]["mrr_at_5"] == pytest.approx(23 / 60)
    assert summaries["hybrid", "paraphrase"]["mrr_at_5"] == pytest.approx(17 / 40)
    assert summaries["bm25", "paraphrase"]["hit_at_5"] == 0.75
    assert summaries["hybrid", "paraphrase"]["hit_at_5"] == 0.75
    assert summaries["bm25", "operational"]["mrr_at_5"] == 1
    assert summaries["hybrid", "operational"]["mrr_at_5"] == 0.2
    assert result["no_evidence_queries"] == 1
    assert all(row["query_id"] != "removed" for row in result["queries"])
    win = next(
        row for row in result["queries"] if row["query_id"] == "win" and row["method"] == "bm25"
    )
    assert win["first_sufficient_rank"] == 3  # e2 is independently sufficient.
    paired = result["paired_hybrid_vs_bm25"]
    assert (paired["n"], paired["wins"], paired["losses"], paired["ties"]) == (4, 1, 1, 2)
    assert paired["mean_mrr_delta"] == pytest.approx(1 / 24)
    low, high = paired["bootstrap_95_percentile_interval"]
    assert -0.5 <= low < paired["mean_mrr_delta"] < high <= 2 / 3 + 1e-12
    assert score_run(run, gold) == result  # Fixed bootstrap RNG is reproducible.


@pytest.mark.parametrize(
    "mutation, message",
    [
        ("digest", "different public data"),
        ("duplicate_row", "Duplicate ranking"),
        ("duplicate_passage", "five distinct passages"),
        ("too_many", "five distinct passages"),
        ("incomplete", "entire split"),
    ],
)
def test_evaluator_rejects_invalid_saved_runs(mutation, message):
    run, gold = scoring_fixture()
    if mutation == "digest":
        run.public_digest = "wrong"
    elif mutation == "duplicate_row":
        run.rankings.append(run.rankings[0].model_copy(deep=True))
    elif mutation == "duplicate_passage":
        run.rankings[0].passages.append(run.rankings[0].passages[0])
    elif mutation == "too_many":
        run.rankings[0].passages = [RankedPassage(passage_id=str(i), score=0) for i in range(6)]
    else:
        run.rankings.pop()
    with pytest.raises(ValueError, match=message):
        score_run(run, gold)
