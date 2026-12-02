from collections import defaultdict

import pytest
from pydantic import ValidationError

from sanad.benchmark import GoldBundle, build_benchmark
from sanad.evaluation.retrieval import score_run
from sanad.public import PublicBundle
from sanad.retrieval import rank_bundle


def test_benchmark_split_and_removed_evidence(tmp_path):
    assert build_benchmark(tmp_path) == {"dev": 12, "test": 30}
    families = []
    for split in ("dev", "test"):
        bundle = PublicBundle.model_validate_json((tmp_path / split / "public.json").read_bytes())
        gold = GoldBundle.model_validate_json((tmp_path / split / "gold.json").read_bytes())
        families.append({row.scenario for row in gold.judgments})
        cases = {case.case_id: {p.passage_id for p in case.passages} for case in bundle.cases}
        by_incident = defaultdict(dict)
        for row in gold.judgments:
            assert set(row.sufficient) <= cases[row.case_id]
            if row.wording == "paraphrase":
                by_incident[row.incident][bool(row.sufficient)] = row
        for pair in by_incident.values():
            if False in pair:
                full, stripped = pair[True], pair[False]
                assert cases[full.case_id] - set(full.sufficient) == cases[stripped.case_id]
        assert len(by_incident) == (12 if split == "dev" else 24)
        assert sum(False in pair for pair in by_incident.values()) == (0 if split == "dev" else 6)
    assert families[0].isdisjoint(families[1])


def test_ranker_input_rejects_private_fields():
    public = {
        "cases": [
            {"case_id": "c", "passages": [{"passage_id": "x", "text": "log", "data": {"stock": 3}}]}
        ],
        "queries": [{"query_id": "q", "case_id": "c", "text": "what happened?"}],
    }
    with pytest.raises(ValidationError, match="extra_forbidden"):
        PublicBundle.model_validate(public)


def test_bm25_scores_citations_from_same_incident():
    public = PublicBundle.model_validate(
        {
            "cases": [
                {
                    "case_id": "c",
                    "passages": [
                        {"passage_id": "b", "text": "Dock closed for repairs"},
                        {"passage_id": "a", "text": "No pump for r-19"},
                    ],
                },
                {"case_id": "d", "passages": [{"passage_id": "z", "text": "Pump was on loan"}]},
            ],
            "queries": [
                {"case_id": "c", "query_id": "q", "text": "Pump for r-19"},
                {"case_id": "d", "query_id": "r", "text": "Where was the pump?"},
            ],
        }
    )
    run = rank_bundle(public, ("bm25",))
    assert [[p.passage_id for p in ranking.passages] for ranking in run.rankings] == [
        ["a", "b"],
        ["z"],
    ]
    gold = GoldBundle.model_validate(
        {
            "version": "test",
            "split": "test",
            "public_digest": public.digest(),
            "judgments": [
                {
                    "case_id": "c",
                    "query_id": "q",
                    "incident": "i",
                    "wording": "paraphrase",
                    "scenario": "g",
                    "condition": "inventory",
                    "injected": True,
                    "activated": True,
                    "sufficient": ["b"],
                },
                {
                    "case_id": "d",
                    "query_id": "r",
                    "incident": "j",
                    "wording": "paraphrase",
                    "scenario": "g",
                    "condition": "inventory",
                    "injected": True,
                    "activated": True,
                },
            ],
        }
    )
    summary = score_run(run, gold)
    assert summary["summary"][0]["mrr_at_5"] == 0.5
    assert summary["no_evidence_queries"] == 1
    with pytest.raises(ValueError, match="different public data"):
        score_run(run, gold.model_copy(update={"public_digest": "different"}))
