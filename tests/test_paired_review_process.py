"""Review completeness is checked before labels become ranking gold."""

from copy import deepcopy
from pathlib import Path
from runpy import run_path

import pytest

compare = run_path(str(Path(__file__).parents[1] / "scripts/compare_paired_reviews.py"))["compare"]


def packet_and_review():
    packet = {
        "public_sha256": "frozen",
        "cases": [
            {
                "case_id": "c",
                "passages": [{"passage_id": "p"}],
                "decisions": [
                    {
                        "decision_id": "d",
                        "operational_query_id": "qo",
                        "ordinary_query_id": "qp",
                    }
                ],
            }
        ],
    }
    review = {
        "public_sha256": "frozen",
        "judgments": [
            {
                "decision_id": "d",
                "passage_id": "p",
                "label": "sufficient",
                "rationale": "The passage states the target, decision and reason.",
            }
        ],
        "query_issues": [],
    }
    return packet, review


@pytest.mark.parametrize("defect", ["duplicate", "missing", "wrong_packet"])
def test_incomplete_or_wrong_packet_cannot_be_adjudicated(defect):
    packet, left = packet_and_review()
    right = deepcopy(left)
    if defect == "duplicate":
        right["judgments"] *= 2
    elif defect == "missing":
        right["judgments"] = []
    else:
        right["public_sha256"] = "different"
    with pytest.raises(ValueError):
        compare(packet, left, right)


def test_scope_issue_prevents_automatic_acceptance_despite_label_agreement():
    packet, review = packet_and_review()
    review["query_issues"] = [{"decision_id": "d", "severity": "medium", "issue": "Scope"}]
    comparison, draft = compare(packet, review, review)
    assert comparison["agreement_pairs"] == 1
    assert draft["decisions"][0]["status"] == "needs_review"
    assert draft["status"] == "draft_requires_adjudicator_review"


def test_disagreement_is_retained_for_explicit_review():
    packet, left = packet_and_review()
    right = deepcopy(left)
    right["judgments"][0]["label"] = "insufficient"
    comparison, draft = compare(packet, left, right)
    assert comparison["agreement_pairs"] == 0
    assert comparison["disagreements"][0]["right"]["label"] == "insufficient"
    assert draft["decisions"][0]["status"] == "needs_review"
