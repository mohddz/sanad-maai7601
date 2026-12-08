"""Complete matrices and evidence rationales are required before adjudication."""

from copy import deepcopy
from pathlib import Path
from runpy import run_path

import pytest

module = run_path(str(Path(__file__).parents[1] / "scripts/compare_document_reviews.py"))


def fixture():
    packet = {
        "public_sha256": "sha",
        "passages": [{"passage_id": "p1"}, {"passage_id": "p2"}],
        "questions": [{"query_id": "q"}],
    }
    review = {
        "public_sha256": "sha",
        "passage_ids": ["p1", "p2"],
        "queries": [
            {
                "query_id": "q",
                "labels": ["S", "I"],
                "rationales": [
                    {"passage_id": "p1", "label": "S", "rationale": "States outcome and cause."}
                ],
                "issues": [],
            }
        ],
    }
    return packet, review


@pytest.mark.parametrize("defect", ["order", "width", "rationale", "query"])
def test_incomplete_or_shifted_matrices_cannot_become_gold(defect):
    packet, review = fixture()
    if defect == "order":
        review["passage_ids"].reverse()
    elif defect == "width":
        review["queries"][0]["labels"].pop()
    elif defect == "rationale":
        review["queries"][0]["rationales"].clear()
    else:
        review["queries"].clear()
    with pytest.raises(ValueError):
        module["index_review"](packet, review)


def test_disagreement_is_kept_unresolved_for_adjudicator():
    packet, left = fixture()
    right = deepcopy(left)
    right["queries"][0]["labels"][0] = "A"
    right["queries"][0]["rationales"][0]["label"] = "A"
    comparison, draft = module["compare"](packet, left, right)
    assert comparison["pairs_per_reviewer"] == 2
    assert comparison["agreement_pairs"] == 1
    assert comparison["disagreements"][0]["right"] == "A"
    assert draft["queries"][0]["status"] == "needs_review"
