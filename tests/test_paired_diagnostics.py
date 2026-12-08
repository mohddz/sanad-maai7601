"""Toy-only validation of post hoc controls and censored support ordering."""

import pytest

from sanad.evaluation.paired_diagnostics import diagnose, pair_state, preference
from sanad.evaluation.paired_flood import Adjudication
from sanad.public import Case, Passage, PublicBundle, Query
from sanad.retrieval import METHODS, RankedPassage, Ranking, Run


def toy():
    passages = [
        Passage(passage_id="long", text="long a b c d e f g"),
        Passage(passage_id="a", text="alpha aa bb cc"),
        Passage(passage_id="b", text="beta dd ee ff"),
        Passage(passage_id="tie", text="other gg hh ii"),
        *[Passage(passage_id=f"n{i}", text=f"none{i}") for i in range(8)],
    ]
    public = PublicBundle(
        cases=[Case(case_id="c", passages=passages)],
        queries=[
            Query(query_id=d + s, case_id="c", text=d + s)
            for d in ("a", "b")
            for s in ("ordinary", "operational")
        ],
    )
    labels = Adjudication(
        public_sha256="public-bytes",
        decisions=[
            dict(
                decision_id=d,
                case_id="c",
                ordinary_query_id=d + "ordinary",
                operational_query_id=d + "operational",
                status="answerable",
                sufficient_ids=[d],
                reason="Toy decision and cause.",
            )
            for d in ("a", "b")
        ],
    )
    rankings = []
    for q in public.queries:
        own = q.query_id[0]
        other = "b" if own == "a" else "a"
        for method in METHODS:
            rankings.append(
                Ranking(
                    query_id=q.query_id,
                    method=method,
                    passages=[
                        RankedPassage(passage_id=p, score=5.0 - i)
                        for i, p in enumerate(["long", own, other, "tie", "n0"])
                    ],
                )
            )
    run = Run(public_digest=public.digest(), settings={}, rankings=rankings)
    return public, labels, run


def test_longest_last_control_averages_exactly_across_remaining_length_ties():
    public, labels, run = toy()
    out = diagnose(public, labels, run, "public-bytes")
    # Each gold note has uniform rank 1,2,3 after the long negative is demoted.
    assert out["longest_last"]["expected_mrr_at_5"] == pytest.approx(11 / 18)
    assert out["longest_last"]["expected_hit_at_5"] == 1
    assert out["longest_last"]["unique_longest_insufficient_incidents"] == 1


def test_support_preference_does_not_claim_top_one_correctness():
    public, labels, run = toy()
    assert all(r.passages[0].passage_id == "long" for r in run.rankings)
    out = diagnose(public, labels, run, "public-bytes")
    assert all(s["both_preferred"] == 1 for s in out["support_preference"]["summary"])
    assert all(s["unresolved"] == 0 for s in out["support_preference"]["summary"])


@pytest.mark.parametrize(
    "own,other,expected",
    [
        (None, None, None),
        (2, None, True),
        (None, 2, False),
        (2, 4, True),
        (4, 2, False),
    ],
)
def test_top_five_censoring_does_not_invent_unobserved_ranks(own, other, expected):
    assert preference(own, other) is expected


def test_known_failure_takes_precedence_over_an_unresolved_other_query():
    assert pair_state([None, False]) == "not_both"
    assert pair_state([None, True]) == "unresolved"


def test_incomplete_rankings_and_wrong_identity_are_rejected():
    public, labels, run = toy()
    with pytest.raises(ValueError, match="identity"):
        diagnose(public, labels, run, "different")
    run.rankings.pop()
    with pytest.raises(ValueError, match="Missing"):
        diagnose(public, labels, run, "public-bytes")
