"""Saved-ranking component diagnostics verified with hand-calculated toy metrics."""

import copy
import json
import sys

import numpy as np
import pytest

from sanad.evaluation.component_audit import audit_components, main


@pytest.fixture
def metrics():
    # Source order intentionally differs from lexical order; q-none is unscored.
    ranks = {
        "q-z": (1, 2, None),
        "q-none": (None, None, None),
        "q-a": (None, 1, 2),
        "q-m": (None, None, None),
        "q-b": (5, None, 1),
    }
    rows = []
    for query_id, values in ranks.items():
        eligible = query_id != "q-none"
        for method, rank in zip(("bm25", "bge", "hybrid"), values, strict=True):
            rows.append(
                {
                    "query_id": query_id,
                    "method": method,
                    "eligible": eligible,
                    "first_relevant_rank": rank,
                    "rr_at_5": (0.0 if rank is None else 1 / rank) if eligible else None,
                    "hit_at_5": float(rank is not None) if eligible else None,
                }
            )
    return {
        "dataset": "Toy external evidence",
        "public_digest": "toy-digest",
        "review_budget": 5,
        "documents": 8,
        "inference_claims": 5,
        "scored_claims": 4,
        "excluded_no_evidence": ["q-none"],
        "queries": rows,
        "summary": [{"method": method, "n": 4} for method in ("bm25", "bge", "hybrid")],
    }


def test_hand_calculated_deltas_overlap_and_source_order(metrics):
    original = copy.deepcopy(metrics)
    result = audit_components(metrics)
    assert metrics == original
    assert result["status"].startswith("POST HOC")
    assert result["source"]["query_order"] == ["q-z", "q-none", "q-a", "q-m", "q-b"]
    assert result["source"]["eligible_query_ids"] == ["q-z", "q-a", "q-m", "q-b"]
    assert result["source"]["documents"] == 8
    assert result["error_overlap"] == {"all_three_miss_count": 1, "all_three_miss_ids": ["q-m"]}
    comparisons = result["paired"]
    assert [(row["left"], row["right"]) for row in comparisons] == [
        ("hybrid", "bm25"),
        ("bge", "bm25"),
        ("hybrid", "bge"),
    ]
    for row, delta, counts, rescues, drops in zip(
        comparisons,
        [0.075, 0.075, 0.0],
        [(2, 1, 1), (1, 2, 1), (1, 2, 1)],
        [["q-a"], ["q-a"], ["q-b"]],
        [["q-z"], ["q-b"], ["q-z"]],
        strict=True,
    ):
        assert row["n"] == 4
        assert row["mean_mrr_delta"] == pytest.approx(delta)
        assert (row["wins"], row["losses"], row["ties"]) == counts
        assert row["rescued_hit_count"] == len(rescues)
        assert row["rescued_query_ids"] == rescues
        assert row["dropped_hit_count"] == len(drops)
        assert row["dropped_query_ids"] == drops


def test_first_hit_budgets_and_equal_cost_inspection(metrics):
    methods = {row["method"]: row for row in audit_components(metrics)["methods"]}
    assert methods["bm25"]["first_hit_rank_counts"] == {
        "1": 1,
        "2": 0,
        "3": 0,
        "4": 0,
        "5": 1,
        "miss": 2,
    }
    assert methods["bm25"]["mean_capped_inspected_passages"] == 4
    assert methods["bge"]["mean_capped_inspected_passages"] == 3.25
    assert methods["hybrid"]["mean_capped_inspected_passages"] == 3.25
    for method, expected_counts in [("bm25", [1, 1, 1, 1, 2]), ("bge", [1, 2, 2, 2, 2])]:
        budgets = methods[method]["cumulative_hit_at_budget"]
        assert [row["budget"] for row in budgets] == [1, 2, 3, 4, 5]
        assert [row["hits"] for row in budgets] == expected_counts
        assert [row["rate"] for row in budgets] == [count / 4 for count in expected_counts]
    for row in methods.values():
        assert sum(row["first_hit_rank_counts"].values()) == row["n"]
        assert row["cumulative_hit_at_budget"][-1]["hits"] == 2


def test_bootstrap_is_paired_deterministic_and_preserves_source_order(metrics):
    result = audit_components(metrics)
    assert result == audit_components(metrics)
    differences = np.asarray([-1, 0.5, 0, 0.8])
    indices = np.random.default_rng(7601).integers(0, 4, size=(10_000, 4))
    expected = np.quantile(differences[indices].mean(axis=1), [0.025, 0.975])
    assert result["paired"][0]["bootstrap_95_percentile_interval"] == pytest.approx(expected)
    assert result["paired"][0]["bootstrap_seed"] == 7601
    assert result["paired"][0]["bootstrap_resamples"] == 10_000


def test_only_known_control_rows_are_ignored(metrics):
    metrics["queries"].extend(
        {"method": method}
        for method in (
            "descending_token_length",
            "ascending_document_id",
            "uniform_random_expected",
        )
    )
    assert audit_components(metrics)["source"]["scored_claims"] == 4
    metrics["queries"].append({"method": "new_control"})
    with pytest.raises(ValueError, match="Unknown method"):
        audit_components(metrics)


@pytest.mark.parametrize("rank", [0, 6, -1, 1.5, True, "1"])
def test_invalid_first_rank_rejected(metrics, rank):
    metrics["queries"][0]["first_relevant_rank"] = rank
    with pytest.raises(ValueError, match="first_relevant_rank"):
        audit_components(metrics)


@pytest.mark.parametrize(
    "field,value", [("rr_at_5", 0.5), ("rr_at_5", float("nan")), ("rr_at_5", True), ("hit_at_5", 0)]
)
def test_inconsistent_reciprocal_rank_or_hit_rejected(metrics, field, value):
    metrics["queries"][0][field] = value
    with pytest.raises(ValueError, match=field):
        audit_components(metrics)


@pytest.mark.parametrize("defect", ["duplicate", "missing_method", "different_id", "eligibility"])
def test_invalid_method_query_coverage_and_eligibility_rejected(metrics, defect):
    if defect == "duplicate":
        metrics["queries"].append(metrics["queries"][0].copy())
    elif defect == "missing_method":
        metrics["queries"].pop()
    elif defect == "different_id":
        metrics["queries"][0]["query_id"] = "other"
    else:
        metrics["queries"][1]["eligible"] = False
    with pytest.raises(ValueError):
        audit_components(metrics)


@pytest.mark.parametrize("field", ["first_relevant_rank", "rr_at_5", "hit_at_5"])
def test_ineligible_scores_must_be_null(metrics, field):
    metrics["queries"][3][field] = 0
    with pytest.raises(ValueError, match="Ineligible"):
        audit_components(metrics)


def test_no_eligible_queries_rejected(metrics):
    for row in metrics["queries"]:
        row.update(eligible=False, first_relevant_rank=None, rr_at_5=None, hit_at_5=None)
    with pytest.raises(ValueError, match="eligible query"):
        audit_components(metrics)


@pytest.mark.parametrize(
    "field,value",
    [
        ("review_budget", 4),
        ("inference_claims", 6),
        ("scored_claims", 5),
        ("excluded_no_evidence", []),
        ("documents", 0),
    ],
)
def test_inconsistent_source_totals_rejected(metrics, field, value):
    metrics[field] = value
    with pytest.raises(ValueError):
        audit_components(metrics)


def test_inconsistent_summary_n_rejected(metrics):
    metrics["summary"][0]["n"] = 5
    with pytest.raises(ValueError, match="summary n"):
        audit_components(metrics)


def test_cli_creates_json_exclusively(metrics, tmp_path, monkeypatch):
    source = tmp_path / "metrics.json"
    output = tmp_path / "audit.json"
    source.write_text(json.dumps(metrics), encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["component_audit", "--metrics", str(source), "--out", str(output)]
    )
    main()
    assert json.loads(output.read_text(encoding="utf-8")) == audit_components(metrics)
    saved = output.read_bytes()
    with pytest.raises(FileExistsError):
        main()
    assert output.read_bytes() == saved
