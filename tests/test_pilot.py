"""Synthetic-only pilot scoring checks; no benchmark or pilot artifacts read."""

import json

import pytest

from sanad.evaluation.pilot import PairJudgment, PilotLabels, main, score_pilot
from sanad.public import Case, Passage, PublicBundle, Query
from sanad.retrieval import METHODS, RankedPassage, Ranking, Run


def _fixture():
    public = PublicBundle(
        cases=[
            Case(
                case_id="case",
                passages=[
                    Passage(passage_id="a", text="R71"),
                    Passage(passage_id="b", text="r72 longer record"),
                    Passage(passage_id="c", text="Much longer irrelevant operations record here"),
                ],
            )
        ],
        queries=[
            Query(query_id=q, case_id="case", text="Why r72, not R99?")
            for q in ("answer", "zero", "ambiguous")
        ],
    )
    labels = PilotLabels(
        public_digest=public.digest(),
        metadata={"reviewers": ["AI A", "AI B"]},
        items=[
            PairJudgment(
                query_id=q.query_id,
                case_id=q.case_id,
                passage_id=p.passage_id,
                label=(
                    "ambiguous"
                    if q.query_id == "ambiguous" and p.passage_id == "a"
                    else "sufficient"
                    if q.query_id != "zero" and p.passage_id in {"b", "c"}
                    else "insufficient"
                ),
                rationale="Synthetic fixture",
            )
            for q in public.queries
            for p in public.cases[0].passages
        ],
    )
    run = Run(
        public_digest=public.digest(),
        settings={},
        rankings=[
            Ranking(
                query_id=q.query_id,
                method=method,
                passages=[
                    RankedPassage(passage_id=pid, score=3 - i)
                    for i, pid in enumerate(("a", "b", "c"))
                ],
            )
            for method in METHODS
            for q in public.queries
        ],
    )
    return public, labels, run


def test_multi_positive_scores_and_whole_question_exclusions():
    public, labels, run = _fixture()
    result = score_pilot(public, labels, run)
    assert result["counts"] == {
        "questions": 3,
        "pairs": 9,
        "answerable_questions": 1,
        "ambiguous_questions": 1,
        "no_positive_questions": 1,
    }
    rows = {row["method"]: row for row in result["summary"]}
    assert all(row["n"] == 1 for row in rows.values())
    for method in METHODS:
        assert rows[method]["mrr_at_5"] == 0.5
        assert rows[method]["hit_at_5"] == 1
    assert rows["uniform_random_expected"]["mrr_at_5"] == pytest.approx(5 / 6)
    assert rows["descending_token_length"]["mrr_at_5"] == 1
    assert rows["ascending_token_length"]["mrr_at_5"] == 0.5
    assert rows["operational_id_overlap"]["mrr_at_5"] == 1
    assert rows["opaque_id_order"]["mrr_at_5"] == 0.5
    assert result["queries"][0]["sufficient_count"] == 2
    assert result["queries"][0]["first_sufficient_rank"]["bm25"] == 2
    assert "Why r72" not in json.dumps(result)
    assert "exploratory" in result["analysis"]


def test_identifier_control_is_case_insensitive_and_ties_use_opaque_ids():
    public, labels, run = _fixture()
    public.queries[0].text = "R72"
    public.cases[0].passages[0].text = "r72"
    labels.public_digest = run.public_digest = public.digest()
    result = score_pilot(public, labels, run)
    row = next(row for row in result["summary"] if row["method"] == "operational_id_overlap")
    assert row["mrr_at_5"] == 0.5  # a and b overlap equally; a sorts first


@pytest.mark.parametrize(
    "mutation",
    [
        "label_digest",
        "run_digest",
        "missing_pair",
        "duplicate_pair",
        "foreign_pair",
        "wrong_case",
        "foreign_ranking",
        "duplicate_ranking",
        "missing_method",
        "foreign_passage",
        "duplicate_passage",
        "short_ranking",
    ],
)
def test_invalid_labels_and_rankings_rejected(mutation):
    public, labels, run = _fixture()
    if mutation == "label_digest":
        labels.public_digest = "wrong"
    elif mutation == "run_digest":
        run.public_digest = "wrong"
    elif mutation == "missing_pair":
        labels.items.pop()
    elif mutation == "duplicate_pair":
        labels.items.append(labels.items[0])
    elif mutation == "foreign_pair":
        labels.items[0].passage_id = "foreign"
    elif mutation == "wrong_case":
        labels.items[0].case_id = "other"
    elif mutation == "foreign_ranking":
        run.rankings[0].query_id = "foreign"
    elif mutation == "duplicate_ranking":
        run.rankings.append(run.rankings[0])
    elif mutation == "missing_method":
        run.rankings.pop()
    elif mutation == "foreign_passage":
        run.rankings[0].passages[0].passage_id = "foreign"
    elif mutation == "duplicate_passage":
        run.rankings[0].passages[0].passage_id = "b"
    else:
        run.rankings[0].passages.pop()
    with pytest.raises(ValueError):
        score_pilot(public, labels, run)


def test_no_eligible_questions_reports_null_metrics():
    public, labels, run = _fixture()
    for item in labels.items:
        item.label = "insufficient"
    result = score_pilot(public, labels, run)
    assert result["counts"]["no_positive_questions"] == 3
    assert result["queries"] == []
    assert all(
        row["n"] == 0 and row["mrr_at_5"] is None and row["hit_at_5"] is None
        for row in result["summary"]
    )


def test_cli_roundtrip(tmp_path, monkeypatch):
    public, labels, run = _fixture()
    paths = {name: tmp_path / (name + ".json") for name in ("public", "labels", "rankings", "out")}
    for name, value in (("public", public), ("labels", labels), ("rankings", run)):
        paths[name].write_text(value.model_dump_json())
    monkeypatch.setattr(
        "sys.argv",
        ["pilot", *[part for name, path in paths.items() for part in ("--" + name, str(path))]],
    )
    main()
    assert json.loads(paths["out"].read_text()) == score_pilot(public, labels, run)
