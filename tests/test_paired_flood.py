"""Toy-only checks: these tests never open the prospective or original audit data."""

import copy
import itertools
import json
from hashlib import sha256

import pytest
from pydantic import ValidationError

from sanad.evaluation.paired_flood import (
    Adjudication,
    ReviewPacket,
    Source,
    expected_tied,
    incident_bootstrap,
    opaque_id,
    prepare,
    score,
)
from sanad.public import PublicBundle
from sanad.retrieval import METHODS, RankedPassage, Ranking, Run


def toy_case(index="toy-1", split="test"):
    return {
        "source_case_id": index,
        "split": split,
        "family": split + "-toy-family",
        "target_request": "REQ-123",
        "messages": [
            {"record_id": str(i), "kind": kind, "text": text}
            for i, kind, text in [
                (0, "support_a", "REQ-123 moved because road closed."),
                (1, "support_b", "REQ-123 waited because stock unavailable."),
                (2, "wrong_request", "ALT-321 waited because stock unavailable in another yard."),
                (3, "symptom", "REQ-123 was late and its arrival estimate was revised again."),
                *[
                    (i, "context", "A routine local weather and water level update.")
                    for i in range(4, 12)
                ],
            ]
        ],
        "decisions": [
            {
                "decision_id": d,
                "operational": operational,
                "ordinary": ordinary,
                "support_record_ids": [str(i)],
                "reason": "Independently stated reason.",
            }
            for i, d, operational, ordinary in [
                (0, "a", "Why was REQ-123 rerouted?", "Why did REQ-123 take a different route?"),
                (1, "b", "Why was REQ-123 held?", "Why did REQ-123 have to wait?"),
            ]
        ],
    }


def build_toy(tmp_path, cases=None):
    source = tmp_path / "toy.json"
    source.write_text(json.dumps({"version": "toy-v1", "cases": cases or [toy_case()]}))
    prepare(source, tmp_path / "out")
    raw = (tmp_path / "out/public-test.json").read_bytes()
    public = PublicBundle.model_validate_json(raw)
    packet = ReviewPacket.model_validate_json((tmp_path / "out/review-test.json").read_bytes())
    author = json.loads((tmp_path / "out/author-key.json").read_bytes())
    author_decisions = {d["decision_id"]: d for d in author["decisions"]}
    adjudication = Adjudication.model_validate(
        {
            "public_sha256": sha256(raw).hexdigest(),
            "decisions": [
                {
                    "decision_id": d.decision_id,
                    "case_id": c.case_id,
                    "operational_query_id": d.operational_query_id,
                    "ordinary_query_id": d.ordinary_query_id,
                    "status": "answerable",
                    "sufficient_ids": author_decisions[d.decision_id]["support_ids"],
                    "reason": "Toy visible evidence.",
                }
                for c in packet.cases
                for d in c.decisions
            ],
        }
    )
    rankings = []
    for query in public.queries:
        case = next(c for c in public.cases if c.case_id == query.case_id)
        for method in METHODS:
            rankings.append(
                Ranking(
                    query_id=query.query_id,
                    method=method,
                    passages=[
                        RankedPassage(passage_id=p.passage_id, score=float(12 - i))
                        for i, p in enumerate(case.passages[:5])
                    ],
                )
            )
    run = Run(public_digest=public.digest(), settings={}, rankings=rankings)
    return public, packet, adjudication, run, author, sha256(raw).hexdigest()


def test_prepare_ids_ignore_text_intentions_and_public_allowlist(tmp_path):
    source = {"version": "toy-v1", "cases": [toy_case()]}
    before = tmp_path / "before.json"
    before.write_text(json.dumps(source))
    prepare(before, tmp_path / "one")
    source["cases"][0]["decisions"][0]["support_record_ids"] = ["4"]
    source["cases"][0]["messages"][0]["text"] = "A changed note."
    source["cases"][0]["messages"][0]["kind"] = "changed-intention"
    after = tmp_path / "after.json"
    after.write_text(json.dumps(source))
    prepare(after, tmp_path / "two")
    a = PublicBundle.model_validate_json((tmp_path / "one/public-test.json").read_bytes())
    b = PublicBundle.model_validate_json((tmp_path / "two/public-test.json").read_bytes())
    assert [c.case_id for c in a.cases] == [c.case_id for c in b.cases]
    assert [p.passage_id for p in a.cases[0].passages] == [
        p.passage_id for p in b.cases[0].passages
    ]
    assert [q.query_id for q in a.queries] == [q.query_id for q in b.queries]
    assert a.cases[0].case_id == opaque_id("c", "toy-1", "")
    assert set(a.model_dump()) == {"cases", "queries"}
    assert set(a.cases[0].model_dump()) == {"case_id", "passages"}
    assert set(a.cases[0].passages[0].model_dump()) == {"passage_id", "text"}
    dirty = a.model_dump()
    dirty["cases"][0]["passages"][0]["kind"] = "private"
    with pytest.raises(ValidationError, match="Extra inputs"):
        PublicBundle.model_validate(dirty)
    packet = json.loads((tmp_path / "one/review-test.json").read_bytes())
    assert (
        packet["public_sha256"]
        == sha256((tmp_path / "one/public-test.json").read_bytes()).hexdigest()
    )
    assert set(packet["cases"][0]) == {"case_id", "passages", "decisions"}


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda s: s["cases"][0]["messages"].pop(), "12"),
        (lambda s: s["cases"][0]["messages"][1].update(record_id="0"), "Duplicate source record"),
        (lambda s: s["cases"][0]["decisions"][1].update(support_record_ids=["0"]), "disjoint"),
        (lambda s: s["cases"].append(toy_case("toy-2", "dev")), "Wording families"),
    ],
)
def test_structural_constraints(mutation, match):
    source = {"version": "toy-v1", "cases": [toy_case()]}
    mutation(source)
    if match == "Wording families":
        source["cases"][1]["family"] = source["cases"][0]["family"]
    with pytest.raises(ValidationError, match=match):
        Source.model_validate(source)


def test_reject_uniquely_longest_support():
    case = toy_case()
    case["messages"][0]["text"] = "long " * 50
    with pytest.raises(ValidationError, match="at least as long"):
        Source.model_validate({"version": "toy-v1", "cases": [case]})


def test_exact_within_tier_expectation_matches_enumeration():
    # Three negatives precede a four-way tie with two supports; cutoff slices tie.
    scores = {"n1": 2, "n2": 2, "n3": 2, "a": 1, "b": 1, "c": 1, "d": 1}
    gold = {"a", "c"}
    rrs, hits = [], []
    for order in itertools.permutations("abcd"):
        first = next(i for i, pid in enumerate(order, 4) if pid in gold)
        rrs.append(1 / first if first <= 5 else 0)
        hits.append(float(first <= 5))
    actual = expected_tied(scores, gold)
    assert actual["expected_mrr_at_5"] == pytest.approx(sum(rrs) / len(rrs))
    assert actual["expected_hit_at_5"] == pytest.approx(sum(hits) / len(hits))
    assert expected_tied(scores, set()) == {"expected_mrr_at_5": 0, "expected_hit_at_5": 0}


def test_bootstrap_averages_tasks_within_incident():
    rows = [{"case_id": "a", "delta": 1}] * 3 + [{"case_id": "b", "delta": -1}]
    result = incident_bootstrap(rows)
    assert result["mean_delta"] == 0  # Task-weighted averaging would incorrectly yield 0.5.
    assert result["n_incidents"] == 2
    assert result["n_tasks"] == 4
    assert result["incident_task_counts"] == {"a": 3, "b": 1}
    assert result["ci95"] == [-1, 1]
    assert result == incident_bootstrap(rows)


def test_swapped_decision_changes_gold_and_wrong_decision_class(tmp_path):
    inputs = build_toy(tmp_path)
    result = score(*inputs)
    rows = [r for r in result["queries"] if r["method"] == "bm25" and r["wording"] == "ordinary"]
    assert [r["first_sufficient_rank"] for r in rows] == [1, 2]
    assert [r["top1_class"] for r in rows] == ["sufficient", "wrong_decision"]
    # Swapping the adjudicated sufficient passage swaps scores without changing rankings.
    amended = inputs[2].model_copy(deep=True)
    amended.decisions[0].sufficient_ids, amended.decisions[1].sufficient_ids = (
        amended.decisions[1].sufficient_ids,
        amended.decisions[0].sufficient_ids,
    )
    changed = score(inputs[0], inputs[1], amended, *inputs[3:])
    rows = [r for r in changed["queries"] if r["method"] == "bm25" and r["wording"] == "ordinary"]
    assert [r["first_sufficient_rank"] for r in rows] == [2, 1]
    random = next(r for r in result["summary"] if r["method"] == "uniform_random")
    assert random["mrr_at_5"] == pytest.approx(sum(1 / i for i in range(1, 6)) / 12)
    assert random["hit_at_5"] == pytest.approx(5 / 12)
    assert all(
        r["shared_order_expected_both_top1_fraction"] == 0
        for r in result["both_decisions_top1"]
        if r["method"] == "uniform_random"
    )


@pytest.mark.parametrize("status", ["excluded", "no_support"])
def test_excludes_both_wordings_but_keeps_other_decision(tmp_path, status):
    inputs = build_toy(tmp_path)
    inputs[2].decisions[0].status = status
    inputs[2].decisions[0].sufficient_ids = []
    result = score(*inputs)
    assert result["counts"]["eligible_queries"] == 2
    assert result["counts"]["status"] == {status: 1, "answerable": 1}
    assert all(r["n_complete_incidents"] == 0 for r in result["both_decisions_top1"])
    assert all(r["n_tasks"] == 1 for r in result["paired_contrasts"])
    assert len(result["exclusions"][0]["query_ids"]) == 2


@pytest.mark.parametrize(
    "corruption,match",
    [
        ("file_digest", "SHA256"),
        ("run_digest", "public_digest"),
        ("duplicate_ranking", "Duplicate ranking"),
        ("missing_method", "every query"),
        ("duplicate_label", "Duplicate adjudicated"),
        ("missing_label", "every decision"),
        ("outside_gold", "outside its case"),
        ("duplicate_passage", "distinct passages"),
        ("wrong_query", "mapping mismatch"),
    ],
)
def test_rejects_malformed_inputs(tmp_path, corruption, match):
    inputs = list(build_toy(tmp_path))
    if corruption == "file_digest":
        inputs[-1] = "bad"
    elif corruption == "run_digest":
        inputs[3].public_digest = "bad"
    elif corruption == "duplicate_ranking":
        inputs[3].rankings.append(inputs[3].rankings[0])
    elif corruption == "missing_method":
        inputs[3].rankings.pop()
    elif corruption == "duplicate_label":
        inputs[2].decisions.append(copy.deepcopy(inputs[2].decisions[0]))
    elif corruption == "missing_label":
        inputs[2].decisions.pop()
    elif corruption == "outside_gold":
        inputs[2].decisions[0].sufficient_ids = ["unknown"]
    elif corruption == "duplicate_passage":
        inputs[3].rankings[0].passages[1] = inputs[3].rankings[0].passages[0]
    elif corruption == "wrong_query":
        inputs[2].decisions[0].ordinary_query_id = "unknown"
    with pytest.raises(ValueError, match=match):
        score(*inputs)


def test_summary_primary_uses_incident_mean_with_unequal_task_counts(tmp_path):
    inputs = build_toy(tmp_path, [toy_case("toy-1"), toy_case("toy-2")])
    inputs[2].decisions[2].status = "excluded"
    inputs[2].decisions[2].sufficient_ids = []
    result = score(*inputs)
    ordinary_bm25 = next(
        r for r in result["summary"] if r["method"] == "bm25" and r["wording"] == "ordinary"
    )
    # Case one: mean(1, 1/2) = 3/4. Case two: sole eligible task = 1/2.
    assert ordinary_bm25["mrr_at_5"] == pytest.approx(5 / 8)
    assert ordinary_bm25["task_mean_mrr_at_5"] == pytest.approx(2 / 3)
    assert ordinary_bm25["n_incidents"] == 2
    assert ordinary_bm25["n_tasks"] == 3


def test_adjudication_draft_cannot_be_scored(tmp_path):
    inputs = build_toy(tmp_path)
    draft = inputs[2].model_dump()
    draft["status"] = "draft_requires_adjudicator_review"
    with pytest.raises(ValidationError, match="Extra inputs"):
        Adjudication.model_validate(draft)
    del draft["status"]
    draft["decisions"][0]["status"] = "needs_review"
    with pytest.raises(ValidationError, match="Input should be"):
        Adjudication.model_validate(draft)


def test_shared_order_is_bounded_but_question_sensitive_order_can_exceed_it(tmp_path):
    inputs = build_toy(tmp_path)
    result = score(*inputs)
    bound = result["query_blind_oracle_bound"]
    assert bound["mrr_at_5"] == 0.75
    assert all(r["mean_delta"] == 0 for r in bound["method_minus_bound"])
    # Put the second decision's distinct support first only for its own queries.
    second = inputs[2].decisions[1]
    qids = {second.operational_query_id, second.ordinary_query_id}
    for ranking in inputs[3].rankings:
        if ranking.query_id in qids:
            ranking.passages[0], ranking.passages[1] = ranking.passages[1], ranking.passages[0]
    result = score(*inputs)
    assert all(
        r["mean_delta"] == 0.25 for r in result["query_blind_oracle_bound"]["method_minus_bound"]
    )


def test_query_blind_bound_accounts_for_a_single_remaining_decision(tmp_path):
    inputs = build_toy(tmp_path, [toy_case("toy-1"), toy_case("toy-2")])
    inputs[2].decisions[2].status = "excluded"
    inputs[2].decisions[2].sufficient_ids = []
    result = score(*inputs)
    assert result["query_blind_oracle_bound"]["mrr_at_5"] == 0.875
