"""Synthetic checks; no actual benchmark questions, passages or outputs loaded."""

import json

import pytest

from sanad.benchmark import GoldBundle, Judgment
from sanad.evaluation.sensitivity import analyze_sensitivity, main, sensitivity_run
from sanad.public import Case, Passage, PublicBundle, Query
from sanad.retrieval import rank_bundle


def _fixture():
    public = PublicBundle(
        cases=[
            Case(
                case_id="case",
                passages=[
                    Passage(passage_id="short", text="target"),
                    Passage(passage_id="long", text="target target " + "filler " * 100),
                ],
            )
        ],
        queries=[Query(query_id="q", case_id="case", text="target")],
    )
    gold = GoldBundle(
        version="synthetic",
        split="dev",
        public_digest=public.digest(),
        judgments=[
            Judgment(
                query_id="q",
                case_id="case",
                incident="i",
                wording="paraphrase",
                scenario="synthetic",
                condition="synthetic",
                injected=True,
                activated=True,
                sufficient=["short"],
            )
        ],
    )
    return public, gold


def test_normalization_changes_rank_for_explainable_length_and_tf_tradeoff():
    public, gold = _fixture()
    # At b=0 there is no length penalty, so tf=2 beats tf=1.
    unnormalized = sensitivity_run(public, 0)
    assert unnormalized.rankings[0].passages[0].passage_id == "long"
    # At b=.75 the 102-token document is penalized versus the one-token document.
    normalized = sensitivity_run(public, 0.75)
    assert normalized.rankings[0].passages[0].passage_id == "short"
    metrics = analyze_sensitivity(public, gold)
    assert metrics["results"][0]["summary"][0]["mrr_at_5"] == 1
    assert metrics["results"][1]["summary"][0]["mrr_at_5"] == 0.5
    assert "post_hoc" in metrics["analysis"]
    assert "filler" not in json.dumps(metrics)
    assert "queries" not in metrics


def test_original_b_is_identical_to_original_ranker_and_does_not_mutate_it():
    public, _ = _fixture()
    expected = rank_bundle(public, ("bm25",))
    assert sensitivity_run(public, 0.75).rankings == expected.rankings
    sensitivity_run(public, 0)
    assert rank_bundle(public, ("bm25",)) == expected
    assert sensitivity_run(public, 0.75).rankings == expected.rankings


def test_equal_scores_use_opaque_id_ties_for_both_settings():
    public, gold = _fixture()
    public.cases[0].passages[0].text = "target"
    public.cases[0].passages[1].text = "target"
    gold.public_digest = public.digest()
    for b in (0, 0.75):
        ids = [p.passage_id for p in sensitivity_run(public, b).rankings[0].passages]
        assert ids == ["long", "short"]


@pytest.mark.parametrize("corruption", ["digest", "foreign_id", "duplicate_query", "case"])
def test_invalid_data_rejected(corruption):
    public, gold = _fixture()
    if corruption == "digest":
        gold.public_digest = "wrong"
    elif corruption == "foreign_id":
        gold.judgments[0].sufficient = ["foreign"]
    elif corruption == "duplicate_query":
        gold.judgments.append(gold.judgments[0])
    else:
        gold.judgments[0].case_id = "foreign"
    with pytest.raises(ValueError):
        analyze_sensitivity(public, gold)


def test_no_evidence_excluded_and_cli_roundtrip(tmp_path, monkeypatch):
    public, gold = _fixture()
    gold.judgments[0].sufficient = []
    result = analyze_sensitivity(public, gold)
    assert all(
        item["summary"] == [] and item["no_evidence_queries"] == 1 for item in result["results"]
    )
    paths = {name: tmp_path / (name + ".json") for name in ("public", "gold", "out")}
    paths["public"].write_text(public.model_dump_json())
    paths["gold"].write_text(gold.model_dump_json())
    monkeypatch.setattr(
        "sys.argv",
        [
            "sensitivity",
            *[part for name, path in paths.items() for part in ("--" + name, str(path))],
        ],
    )
    main()
    assert json.loads(paths["out"].read_text()) == result
