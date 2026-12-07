"""Structural error-audit contracts on invented records only."""

import pytest

from sanad.evaluation.pilot import PairJudgment, PilotLabels
from sanad.evaluation.stress import score_stress
from sanad.evaluation.stress_errors import summarize_errors
from sanad.public import Case, Passage, PublicBundle, Query
from sanad.retrieval import METHODS, RankedPassage, Ranking, Run


def _fixture():
    public = PublicBundle(
        cases=[
            Case(
                case_id="c",
                passages=[
                    Passage(
                        passage_id="reason", text="Crew held until the district signature arrived."
                    ),
                    Passage(
                        passage_id="mention", text="QX-501 appears on the board, without a reason."
                    ),
                    Passage(passage_id="other", text="Unrelated QX-502 finished this morning."),
                ],
            )
        ],
        queries=[
            Query(query_id=q, case_id="c", text="Why did qx-501 wait?")
            for q in ("op1", "op2", "op3", "plain", "ambiguous", "zero")
        ],
    )
    labels = PilotLabels(
        public_digest=public.digest(),
        items=[
            PairJudgment(
                query_id=q.query_id,
                case_id="c",
                passage_id=p.passage_id,
                label=(
                    "ambiguous"
                    if q.query_id == "ambiguous" and p.passage_id == "other"
                    else "sufficient"
                    if p.passage_id == "reason" and q.query_id != "zero"
                    else "insufficient"
                ),
            )
            for q in public.queries
            for p in public.cases[0].passages
        ],
    )
    tops = {
        "bm25": ["reason", "reason", "mention", "other", "reason", "mention"],
        "bge": ["mention", "mention", "other", "reason", "reason", "mention"],
        "hybrid": ["other", "reason", "other", "mention", "reason", "mention"],
    }
    run = Run(
        public_digest=public.digest(),
        settings={},
        rankings=[
            Ranking(
                query_id=q.query_id,
                method=method,
                passages=[
                    RankedPassage(passage_id=pid, score=0)
                    for pid in [top, *(p for p in ("reason", "mention", "other") if p != top)]
                ],
            )
            for method in METHODS
            for q, top in zip(public.queries, tops[method], strict=True)
        ],
    )
    metadata = {
        "incidents": [
            {
                "base_incident_id": "invented-base",
                "case_id": "c",
                "query_variants": [
                    {
                        "query_id": q.query_id,
                        "wording": "operational"
                        if q.query_id.startswith("op")
                        else "ordinary-language",
                    }
                    for q in public.queries
                ],
            }
        ]
    }
    return public, labels, run, metadata


def test_top_one_categories_are_method_specific_and_target_id_is_case_insensitive():
    result = summarize_errors(*_fixture())
    rows = {(r["method"], r["wording"]): r for r in result["rows"]}
    expected = {
        ("bm25", "operational"): (2, 1, 0),
        ("bge", "operational"): (0, 2, 1),
        ("hybrid", "operational"): (1, 0, 2),
        ("bm25", "ordinary-language"): (0, 0, 1),
        ("bge", "ordinary-language"): (1, 0, 0),
        ("hybrid", "ordinary-language"): (0, 1, 0),
    }
    assert set(rows) == set(expected)
    for key, counts in expected.items():
        row = rows[key]
        assert (
            row["sufficient_at_rank_one"],
            row["insufficient_with_target_id"],
            row["insufficient_without_target_id"],
        ) == counts
        assert row["n"] == sum(counts)
    assert "not a semantic error taxonomy" in result["status"]


def test_ambiguity_and_zero_positive_questions_do_not_inflate_error_denominators():
    fixture = _fixture()
    scored = score_stress(*fixture)
    assert scored["counts"]["ambiguous_questions"] == 1
    assert scored["counts"]["no_positive_questions"] == 1
    assert scored["counts"]["answerable_questions"] == 4
    result = summarize_errors(*fixture)
    for method in METHODS:
        rows = [row for row in result["rows"] if row["method"] == method]
        assert sum(row["n"] for row in rows) == 4
        assert {row["wording"]: row["n"] for row in rows} == {
            "operational": 3,
            "ordinary-language": 1,
        }
    # Even with a sufficient top passage, an ambiguous question is ineligible.
    public, labels, run, metadata = fixture
    run.rankings = [
        row.model_copy(update={"passages": list(reversed(row.passages))})
        if row.query_id in {"ambiguous", "zero"}
        else row
        for row in run.rankings
    ]
    assert summarize_errors(public, labels, run, metadata) == result


def test_empty_rankings_are_rejected_instead_of_returning_a_successful_empty_audit():
    public, labels, run, metadata = _fixture()
    run.rankings = []
    with pytest.raises(ValueError, match="every pilot query exactly once"):
        summarize_errors(public, labels, run, metadata)
