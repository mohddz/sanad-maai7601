"""Synthetic tests for exact random expectations and query-blind controls."""

import json
from itertools import permutations

import pytest

from sanad.benchmark import GoldBundle, Judgment
from sanad.evaluation.diagnostics import diagnose, expected_random, main
from sanad.public import Case, Passage, PublicBundle, Query


def _fixture():
    public = PublicBundle(
        cases=[
            Case(
                case_id="c1",
                passages=[
                    Passage(passage_id="a", text="same length"),
                    Passage(passage_id="b", text="gold marker"),
                    Passage(passage_id="c", text="short"),
                ],
            ),
            Case(case_id="c2", passages=[Passage(passage_id="x", text="absent evidence")]),
        ],
        queries=[
            Query(query_id="q1", case_id="c1", text="SECRET QUESTION"),
            Query(query_id="q2", case_id="c1", text="OTHER SECRET QUESTION"),
            Query(query_id="q3", case_id="c2", text="NO EVIDENCE QUESTION"),
        ],
    )
    judgments = [
        Judgment(
            query_id=query.query_id,
            case_id=query.case_id,
            incident=query.case_id,
            wording="paraphrase" if query.query_id != "q2" else "operational",
            scenario="synthetic",
            condition="synthetic",
            injected=True,
            activated=True,
            sufficient=["b"] if query.case_id == "c1" else [],
        )
        for query in public.queries
    ]
    return public, GoldBundle(
        version="tiny", split="dev", public_digest=public.digest(), judgments=judgments
    )


def test_exact_multiple_gold_random_expectations_match_exhaustive_permutations():
    orders = list(permutations(range(6)))
    first_ranks = [next(i for i, pid in enumerate(order, 1) if pid in {0, 1}) for order in orders]
    actual = expected_random(6, 2)
    assert actual["mrr_at_5"] == pytest.approx(
        sum(1 / rank if rank <= 5 else 0 for rank in first_ranks) / len(orders)
    )
    assert actual["hit_at_5"] == pytest.approx(sum(rank <= 5 for rank in first_ranks) / len(orders))
    assert expected_random(10, 1)["hit_at_5"] == 0.5
    assert expected_random(3, 3) == {"mrr_at_5": 1.0, "hit_at_5": 1.0}


def test_ties_case_grouping_no_evidence_and_no_text_output():
    public, gold = _fixture()
    result = diagnose(public, gold)
    length_rows = [row for row in result["summary"] if row["method"] == "descending_token_length"]
    assert len(length_rows) == 2
    assert all(row["n"] == 1 and row["mrr_at_5"] == 0.5 for row in length_rows)
    assert result["excluded_no_evidence_queries"] == {"paraphrase": 1}
    assert result["cases"]["answerable"] == 1
    assert result["cases"]["unique_longest_is_sufficient"] == 0
    assert result["passage_token_lengths"]["sufficient"]["n"] == 1
    serialized = json.dumps(result)
    assert "SECRET QUESTION" not in serialized and "gold marker" not in serialized
    assert "post_hoc" in result["analysis"]
    public.cases[0].passages[1].text = "now uniquely longest gold marker"
    gold.public_digest = public.digest()
    assert diagnose(public, gold)["cases"]["unique_longest_is_sufficient"] == 1


def test_query_blindness_and_multiple_gold_scoring():
    public, gold = _fixture()
    before = diagnose(public, gold)
    for query in public.queries:
        query.text = "entirely changed"
    gold.public_digest = public.digest()
    after = diagnose(public, gold)
    assert before["summary"] == after["summary"]
    gold.judgments[0].sufficient = ["a", "b"]
    result = diagnose(public, gold)
    length_row = next(
        row
        for row in result["summary"]
        if row["method"] == "descending_token_length" and row["wording"] == "paraphrase"
    )
    assert length_row["mrr_at_5"] == 1
    random_row = next(
        row
        for row in result["summary"]
        if row["method"] == "uniform_random_expected" and row["wording"] == "paraphrase"
    )
    assert random_row["mrr_at_5"] == pytest.approx(5 / 6)


@pytest.mark.parametrize(
    "corruption",
    ["digest", "missing_query", "duplicate_query", "case", "unknown_gold", "duplicate_gold"],
)
def test_invalid_joins_rejected(corruption):
    public, gold = _fixture()
    if corruption == "digest":
        gold.public_digest = "wrong"
    elif corruption == "missing_query":
        gold.judgments.pop()
    elif corruption == "duplicate_query":
        gold.judgments.append(gold.judgments[0])
    elif corruption == "case":
        gold.judgments[0].case_id = "c2"
    elif corruption == "unknown_gold":
        gold.judgments[0].sufficient = ["x"]
    else:
        gold.judgments[0].sufficient = ["b", "b"]
    with pytest.raises(ValueError):
        diagnose(public, gold)


def test_module_cli_writes_aggregate_json(tmp_path, monkeypatch):
    public, gold = _fixture()
    public_path, gold_path, out_path = [
        tmp_path / name for name in ("public.json", "gold.json", "out.json")
    ]
    public_path.write_text(public.model_dump_json())
    gold_path.write_text(gold.model_dump_json())
    monkeypatch.setattr(
        "sys.argv",
        [
            "diagnostics",
            "--public",
            str(public_path),
            "--gold",
            str(gold_path),
            "--out",
            str(out_path),
        ],
    )
    main()
    assert json.loads(out_path.read_text()) == diagnose(public, gold)
