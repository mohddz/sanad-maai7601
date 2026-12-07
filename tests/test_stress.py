"""Synthetic tests only; no actual stress or pilot artifacts are read."""

import json

import pytest

from sanad.evaluation.pilot import PairJudgment, PilotLabels, score_pilot
from sanad.evaluation.stress import main, score_stress
from sanad.public import Case, Passage, PublicBundle, Query
from sanad.retrieval import METHODS, RankedPassage, Ranking, Run


def _fixture(hyphen=True):
    target = "QF-247" if hyphen else "QF247"
    public = PublicBundle(
        cases=[
            Case(
                case_id="case",
                passages=[
                    Passage(passage_id="a", text="Another request QF-248 is delayed"),
                    Passage(passage_id="b", text=f"Release for {target.lower()} needs signature"),
                ],
            )
        ],
        queries=[
            Query(query_id=qid, case_id="case", text=f"Why did {target} wait?")
            for qid in ("operational", "ordinary", "zero", "ambiguous")
        ],
    )
    labels = PilotLabels(
        public_digest=public.digest(),
        items=[
            PairJudgment(
                query_id=query.query_id,
                case_id="case",
                passage_id=passage.passage_id,
                label=(
                    "ambiguous"
                    if query.query_id == "ambiguous" and passage.passage_id == "a"
                    else "sufficient"
                    if passage.passage_id == "b" and query.query_id != "zero"
                    else "insufficient"
                ),
            )
            for query in public.queries
            for passage in public.cases[0].passages
        ],
    )
    run = Run(
        public_digest=public.digest(),
        settings={},
        rankings=[
            Ranking(
                query_id=query.query_id,
                method=method,
                passages=[
                    RankedPassage(passage_id="a", score=2),
                    RankedPassage(passage_id="b", score=1),
                ],
            )
            for query in public.queries
            for method in METHODS
        ],
    )
    metadata = {
        "incidents": [
            {
                "base_incident_id": base,
                "case_id": "case",
                "query_variants": [
                    {"query_id": qid, "wording": wording, "text": public.queries[index].text}
                    for qid, wording, index in variants
                ],
            }
            for base, variants in [
                (
                    "base1",
                    [("operational", "operational", 0), ("ordinary", "ordinary-language", 1)],
                ),
                ("base2", [("zero", "operational", 2)]),
                ("base3", [("ambiguous", "ordinary-language", 3)]),
            ]
        ]
    }
    return public, labels, run, metadata


def test_hyphen_control_corrected_case_insensitively_other_methods_unchanged():
    public, labels, run, metadata = _fixture()
    legacy = score_pilot(public, labels, run)
    result = score_stress(public, labels, run, metadata)
    old = {row["method"]: row for row in legacy["summary"]}
    new = {row["method"]: row for row in result["summary"]}
    assert old["operational_id_overlap"]["mrr_at_5"] == 0.5
    assert new["operational_id_overlap"]["mrr_at_5"] == 1
    for method in new:
        if method != "operational_id_overlap":
            assert new[method] == old[method]
    assert all(
        row["first_sufficient_rank"]["operational_id_overlap"] == 1 for row in result["queries"]
    )
    assert "optional hyphen" in result["controls"]["operational_ids"]


def test_nonhyphen_id_matches_legacy_and_ties_are_stable():
    public, labels, run, metadata = _fixture(hyphen=False)
    assert (
        score_stress(public, labels, run, metadata)["summary"]
        == score_pilot(public, labels, run)["summary"]
    )
    public.cases[0].passages[0].text = "QF247 also appears here"
    labels.public_digest = run.public_digest = public.digest()
    result = score_stress(public, labels, run, metadata)
    row = next(row for row in result["summary"] if row["method"] == "operational_id_overlap")
    assert row["mrr_at_5"] == 0.5


def test_wording_summaries_exclusions_random_and_independent_denominators():
    result = score_stress(*_fixture())
    assert result["counts"] == {
        "questions": 4,
        "pairs": 8,
        "answerable_questions": 2,
        "ambiguous_questions": 1,
        "no_positive_questions": 1,
    }
    assert result["independent_incident_counts"]["total"] == 3
    assert result["independent_incident_counts"]["eligible"] == 1
    for row in result["independent_incident_counts"]["by_wording"]:
        assert row["total_questions"] == 2
        assert row["eligible_questions"] == row["eligible_base_incidents"] == 1
        assert row["total_base_incidents"] == 2
    assert all(row["n"] == 1 for row in result["wording_summary"])
    random_rows = [
        row for row in result["wording_summary"] if row["method"] == "uniform_random_expected"
    ]
    assert all(row["mrr_at_5"] == 0.75 and row["hit_at_5"] == 1 for row in random_rows)
    assert {row["wording"] for row in result["wording_summary"]} == {
        "operational",
        "ordinary-language",
    }


@pytest.mark.parametrize(
    "corruption", ["missing", "duplicate", "foreign", "wrong_case", "text", "digest"]
)
def test_bad_metadata_and_digest_rejected(corruption):
    public, labels, run, metadata = _fixture()
    if corruption == "missing":
        metadata["incidents"].pop()
    elif corruption == "duplicate":
        metadata["incidents"].append(metadata["incidents"][0])
    elif corruption == "foreign":
        metadata["incidents"][0]["query_variants"][0]["query_id"] = "foreign"
    elif corruption == "wrong_case":
        metadata["incidents"][0]["case_id"] = "foreign"
    elif corruption == "text":
        metadata["incidents"][0]["query_variants"][0]["text"] = "changed"
    else:
        labels.public_digest = "wrong"
    with pytest.raises(ValueError):
        score_stress(public, labels, run, metadata)


def test_cli_roundtrip(tmp_path, monkeypatch):
    public, labels, run, metadata = _fixture()
    paths = {
        name: tmp_path / f"{name}.json"
        for name in ("public", "labels", "rankings", "metadata", "out")
    }
    for name, model in (("public", public), ("labels", labels), ("rankings", run)):
        paths[name].write_text(model.model_dump_json())
    paths["metadata"].write_text(json.dumps(metadata))
    monkeypatch.setattr(
        "sys.argv",
        ["stress", *[part for name, path in paths.items() for part in ("--" + name, str(path))]],
    )
    main()
    assert json.loads(paths["out"].read_text()) == score_stress(public, labels, run, metadata)
