"""External data eligibility and scoring contracts, using only toy text."""

import copy
import itertools
import json
import sys
from collections import Counter

import pytest

from sanad.evaluation.external import main, prepare_scifact, score_external
from sanad.retrieval import METHODS, RankedPassage, Ranking, Run


@pytest.fixture
def source():
    corpus = [
        {"doc_id": index * 10, "title": f"Title{index}", "abstract": ["word " * index + "."]}
        for index in range(1, 7)
    ]
    claims = [
        {
            "id": 1,
            "claim": "One claim.",
            "evidence": {"10": [{"label": "SUPPORT", "sentences": [0]}]},
            "cited_doc_ids": [10, 20],
        },
        {
            "id": 2,
            "claim": "Second claim.",
            "evidence": {
                "20": [{"label": "CONTRADICT", "sentences": [0]}],
                "30": [{"label": "CONTRADICT", "sentences": [0]}],
            },
            "cited_doc_ids": [20, 30],
        },
        {"id": 3, "claim": "Unknown claim.", "evidence": {}, "cited_doc_ids": [30]},
    ]
    return corpus, claims


@pytest.fixture
def prepared(source):
    return prepare_scifact(*source)


@pytest.fixture
def ranking(prepared):
    public, _ = prepared
    orders = {
        ("1", "bm25"): ["20", "10", "30", "40", "50"],
        ("2", "bm25"): ["10", "40", "50", "60", "30"],
        ("1", "bge"): ["10", "20", "30", "40", "50"],
        ("2", "bge"): ["10", "40", "20", "50", "60"],
        ("1", "hybrid"): ["10", "20", "30", "40", "50"],
        ("2", "hybrid"): ["10", "20", "40", "50", "60"],
    }
    orders.update({("3", method): ["10", "20", "30", "40", "50"] for method in METHODS})
    return Run(
        public_digest=public.digest(),
        settings={},
        rankings=[
            Ranking(
                query_id=query_id,
                method=method,
                passages=[
                    RankedPassage(passage_id=doc_id, score=10 - index)
                    for index, doc_id in enumerate(order)
                ],
            )
            for (query_id, method), order in orders.items()
        ],
    )


def test_preparation_preserves_corpus_and_all_claims_but_not_citation_labels(source):
    public, labels = prepare_scifact(*source)
    assert len(public.cases) == 1
    assert public.cases[0].case_id == "scifact"
    assert [passage.passage_id for passage in public.cases[0].passages] == [
        "10",
        "20",
        "30",
        "40",
        "50",
        "60",
    ]
    assert public.cases[0].passages[0].text == "Title1 word ."
    assert [query.query_id for query in public.queries] == ["1", "2", "3"]
    assert labels["qrels"] == {"1": ["10"], "2": ["20", "30"], "3": []}
    assert labels["excluded_no_evidence"] == ["3"]
    assert labels["source_counts"] == {
        "documents": 6,
        "claims": 3,
        "claims_with_evidence": 2,
        "claims_without_annotated_evidence": 1,
        "relevant_claim_document_pairs": 3,
        "rationales_by_label": {"CONTRADICT": 2, "SUPPORT": 1},
    }
    changed = copy.deepcopy(source)
    changed[1][0]["cited_doc_ids"] = [999, 60]
    changed[1][2]["cited_doc_ids"] = [10, 20, 30]
    assert prepare_scifact(*changed)[1] == labels


@pytest.mark.parametrize("kind", ["document", "claim"])
def test_preparation_rejects_duplicate_normalized_ids(source, kind):
    corpus, claims = source
    if kind == "document":
        corpus.append({**corpus[0], "doc_id": "10"})
    else:
        claims.append({**claims[0], "id": "1"})
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_scifact(corpus, claims)


@pytest.mark.parametrize(
    "evidence",
    [
        {"999": [{"label": "SUPPORT", "sentences": [0]}]},
        {"10": []},
        {"10": [{"label": "NOINFO", "sentences": [0]}]},
        {"10": [{"label": "SUPPORT", "sentences": []}]},
        {"10": [{"label": "SUPPORT", "sentences": [1]}]},
        {"10": [{"label": "SUPPORT", "sentences": [-1]}]},
        {"10": [{"label": "SUPPORT", "sentences": [True]}]},
        {"10": [{"label": "SUPPORT", "sentences": [0, 0]}]},
        [],
    ],
)
def test_preparation_rejects_invalid_evidence_without_silent_exclusion(source, evidence):
    corpus, claims = source
    claims[0]["evidence"] = evidence
    with pytest.raises(ValueError):
        prepare_scifact(corpus, claims)


@pytest.mark.parametrize("field,value", [("title", " "), ("abstract", []), ("abstract", [4])])
def test_preparation_rejects_malformed_corpus_text(source, field, value):
    corpus, claims = source
    corpus[0][field] = value
    with pytest.raises(ValueError):
        prepare_scifact(corpus, claims)


def test_scoring_multiple_gold_and_explicit_no_evidence_exclusion(prepared, ranking):
    public, labels = prepared
    scores = score_external(ranking, public, labels)
    summary = {row["method"]: row for row in scores["summary"]}
    assert scores["inference_claims"] == 3
    assert scores["scored_claims"] == 2
    assert scores["excluded_no_evidence"] == ["3"]
    assert summary["bm25"]["mrr_at_5"] == pytest.approx((1 / 2 + 1 / 5) / 2)
    assert summary["bge"]["mrr_at_5"] == pytest.approx((1 + 1 / 3) / 2)
    assert summary["hybrid"]["mrr_at_5"] == 0.75
    assert summary["descending_token_length"]["mrr_at_5"] == 0.125
    assert summary["descending_token_length"]["hit_at_5"] == 0.5
    assert summary["ascending_document_id"]["mrr_at_5"] == 0.75
    excluded = [row for row in scores["queries"] if row["query_id"] == "3"]
    assert len(excluded) == 6
    assert all(not row["eligible"] and row["rr_at_5"] is None for row in excluded)


def test_uniform_random_control_matches_all_permutations(prepared, ranking):
    public, labels = prepared
    summary = {row["method"]: row for row in score_external(ranking, public, labels)["summary"]}
    documents = [passage.passage_id for passage in public.cases[0].passages]
    per_query = []
    hit_per_query = []
    for relevant in ({"10"}, {"20", "30"}):
        ranks = [
            next(rank for rank, doc_id in enumerate(order, 1) if doc_id in relevant)
            for order in itertools.permutations(documents)
        ]
        per_query.append(sum(1 / rank if rank <= 5 else 0 for rank in ranks) / len(ranks))
        hit_per_query.append(sum(rank <= 5 for rank in ranks) / len(ranks))
    assert summary["uniform_random_expected"]["mrr_at_5"] == pytest.approx(sum(per_query) / 2)
    assert summary["uniform_random_expected"]["hit_at_5"] == pytest.approx(sum(hit_per_query) / 2)


def test_paired_comparison_uses_scored_claims_and_is_deterministic(prepared, ranking):
    public, labels = prepared
    first = score_external(ranking, public, labels)
    assert first == score_external(ranking, public, labels)
    fusion = first["paired"][0]
    assert fusion["n"] == 2
    assert fusion["mean_mrr_delta"] == pytest.approx((0.5 + 0.3) / 2)
    assert fusion["bootstrap_95_percentile_interval"] == pytest.approx([0.3, 0.5])
    assert (fusion["wins"], fusion["losses"], fusion["ties"]) == (2, 0, 0)
    assert fusion["bootstrap_seed"] == 7601


@pytest.mark.parametrize("part", ["labels", "run"])
def test_scoring_rejects_digest_mismatch(prepared, ranking, part):
    public, labels = prepared
    if part == "labels":
        labels["public_digest"] = "different"
    else:
        ranking.public_digest = "different"
    with pytest.raises(ValueError, match="digest"):
        score_external(ranking, public, labels)


@pytest.mark.parametrize("defect", ["missing_method", "duplicate", "short", "unknown", "nan"])
def test_scoring_rejects_incomplete_or_invalid_rankings(prepared, ranking, defect):
    public, labels = prepared
    if defect == "missing_method":
        ranking.rankings = [row for row in ranking.rankings if row.method != "bge"]
    elif defect == "duplicate":
        ranking.rankings.append(ranking.rankings[0])
    elif defect == "short":
        ranking.rankings[0].passages.pop()
    elif defect == "unknown":
        ranking.rankings[0].passages[0].passage_id = "999"
    else:
        ranking.rankings[0].passages[0].score = float("nan")
    with pytest.raises(ValueError):
        score_external(ranking, public, labels)


@pytest.mark.parametrize("defect", ["missing_query", "unknown_doc", "duplicate_doc", "exclusions"])
def test_scoring_rejects_invalid_qrel_joins(prepared, ranking, defect):
    public, labels = prepared
    if defect == "missing_query":
        del labels["qrels"]["1"]
    elif defect == "unknown_doc":
        labels["qrels"]["1"] = ["999"]
    elif defect == "duplicate_doc":
        labels["qrels"]["1"] = ["10", "10"]
    else:
        labels["excluded_no_evidence"] = []
    with pytest.raises(ValueError):
        score_external(ranking, public, labels)


def test_cli_prepares_and_scores_without_overwriting(source, ranking, tmp_path, monkeypatch):
    corpus, claims = source
    corpus_path = tmp_path / "corpus.jsonl"
    claim_path = tmp_path / "claims.jsonl"
    corpus_path.write_text("\n".join(json.dumps(row) for row in corpus))
    claim_path.write_text("\n".join(json.dumps(row) for row in claims))
    prepared_dir = tmp_path / "prepared"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "external",
            "prepare",
            "--corpus",
            str(corpus_path),
            "--claims",
            str(claim_path),
            "--out",
            str(prepared_dir),
        ],
    )
    main()
    with pytest.raises(FileExistsError):
        main()
    ranking_path = tmp_path / "rankings.json"
    ranking_path.write_text(ranking.model_dump_json())
    output_path = tmp_path / "metrics.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "external",
            "score",
            "--public",
            str(prepared_dir / "public.json"),
            "--labels",
            str(prepared_dir / "labels.json"),
            "--rankings",
            str(ranking_path),
            "--out",
            str(output_path),
        ],
    )
    main()
    assert json.loads(output_path.read_text())["scored_claims"] == 2
    with pytest.raises(FileExistsError):
        main()
    assert Counter(row["method"] for row in json.loads(output_path.read_text())["queries"]) == {
        method: 3
        for method in (
            *METHODS,
            "descending_token_length",
            "ascending_document_id",
            "uniform_random_expected",
        )
    }
