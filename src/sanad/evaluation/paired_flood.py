"""Prospective paired-decision audit conversion and frozen-run evaluation.

Author metadata is used during conversion and post-ranking scoring. Neither the
public bundle nor the neutral review packet exposes intentions, kinds, wording
families, or split membership.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from sanad.evaluation.tie_audit import first_gold_bucket
from sanad.public import Case, Passage, PublicBundle, PublicModel, Query
from sanad.retrieval import METHODS, REVIEW_BUDGET, TOKEN, Run

NAMESPACE = "sanad-paired-flood-v1|"
STYLES = ("operational", "ordinary")
# Fixed prospectively; counts exact case-insensitive whole-phrase occurrences.
CAUSAL_CUES = (
    "because",
    "due to",
    "owing to",
    "as a result",
    "therefore",
    "so that",
    "since",
    "for this reason",
)
REQUEST_ID = re.compile(r"(?<!\w)[a-z]+-?\d+(?!\w)", re.IGNORECASE)
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 7601
CONTROLS = (
    "longest",
    "request_id_overlap",
    "causal_cues",
    "source_order",
    "opaque_id_order",
    "uniform_random",
)


def opaque_id(prefix: str, source_case_id: str, index: str) -> str:
    """IDs depend only on source indexes, never on labels or natural language."""
    key = NAMESPACE + source_case_id + ("|" + index if index else "")
    return prefix + "_" + sha256(key.encode()).hexdigest()[:20]


class Message(PublicModel):
    record_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    kind: str = Field(min_length=1)


class Decision(PublicModel):
    decision_id: Literal["a", "b"]
    operational: str = Field(min_length=1)
    ordinary: str = Field(min_length=1)
    support_record_ids: list[str] = Field(min_length=1, max_length=1)
    reason: str = Field(min_length=1)


class SourceCase(PublicModel):
    source_case_id: str = Field(min_length=1)
    split: Literal["dev", "test"]
    family: str = Field(min_length=1)
    target_request: str = Field(min_length=1)
    messages: list[Message] = Field(min_length=12, max_length=12)
    decisions: list[Decision] = Field(min_length=2, max_length=2)

    @model_validator(mode="after")
    def validate_structure(self) -> SourceCase:
        records = {m.record_id: m for m in self.messages}
        if len(records) != len(self.messages):
            raise ValueError("Duplicate source record IDs")
        if {d.decision_id for d in self.decisions} != {"a", "b"}:
            raise ValueError("Each case needs decisions a and b exactly once")
        supports = [d.support_record_ids[0] for d in self.decisions]
        if len(set(supports)) != 2 or not set(supports) <= records.keys():
            raise ValueError("Decision supports must exist and be disjoint")
        lengths = {k: len(TOKEN.findall(v.text)) for k, v in records.items()}
        if max(lengths[k] for k in records.keys() - set(supports)) < max(
            lengths[k] for k in supports
        ):
            raise ValueError("An insufficient passage must be at least as long as both supports")
        return self


class Source(PublicModel):
    version: str = Field(min_length=1)
    cases: list[SourceCase] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_groups(self) -> Source:
        if len({c.source_case_id for c in self.cases}) != len(self.cases):
            raise ValueError("Duplicate source case IDs")
        families: dict[str, str] = {}
        for case in self.cases:
            if case.family in families and families[case.family] != case.split:
                raise ValueError("Wording families must be disjoint across splits")
            families[case.family] = case.split
        return self


class ReviewDecision(PublicModel):
    decision_id: str
    operational_query_id: str
    ordinary_query_id: str
    operational: str
    ordinary: str


class ReviewCase(PublicModel):
    case_id: str
    passages: list[Passage]
    decisions: list[ReviewDecision]


class ReviewPacket(PublicModel):
    public_sha256: str
    cases: list[ReviewCase]


class AdjudicatedDecision(PublicModel):
    decision_id: str
    case_id: str
    operational_query_id: str
    ordinary_query_id: str
    status: Literal["answerable", "excluded", "no_support"]
    sufficient_ids: list[str]
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_status(self) -> AdjudicatedDecision:
        if len(set(self.sufficient_ids)) != len(self.sufficient_ids):
            raise ValueError("Duplicate sufficient IDs")
        if bool(self.sufficient_ids) != (self.status == "answerable"):
            raise ValueError("Only answerable decisions must have nonempty sufficient IDs")
        return self


class Adjudication(PublicModel):
    public_sha256: str
    decisions: list[AdjudicatedDecision]


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _distribution(values: list[int]) -> dict:
    if not values:
        return {"n": 0, "min": None, "max": None, "mean": None, "values": []}
    return {
        "n": len(values),
        "min": min(values),
        "max": max(values),
        "mean": mean(values),
        "values": values,
    }


def prepare(source_path: Path, out: Path) -> dict:
    """Convert the entire source without selecting cases by retrieval performance."""
    raw = source_path.read_bytes()
    source = Source.model_validate_json(raw)
    out.mkdir(parents=True, exist_ok=True)
    author = {
        "version": source.version,
        "source_sha256": sha256(raw).hexdigest(),
        "decisions": [],
        "passages": [],
    }
    collection = {
        "version": source.version,
        "source_sha256": sha256(raw).hexdigest(),
        "id_derivation": {
            "case": "c_ + sha256(namespace + source_case_id)[:20]",
            "passage": "p_ + sha256(namespace + source_case_id + '|' + record_id)[:20]",
            "decision": "d_ + sha256(namespace + source_case_id + '|' + decision_id)[:20]",
            "query": (
                "q_ + sha256(namespace + source_case_id + '|' + decision_id + '/' + style)[:20]"
            ),
            "namespace": NAMESPACE,
        },
        "splits": {},
        "incidents": [],
        "structural_checks": {
            "messages_per_case": 12,
            "decisions_per_case": 2,
            "disjoint_supports": True,
            "length_overlap": True,
            "split_family_disjoint": True,
        },
        "tokenization": TOKEN.pattern,
    }
    for split in ("dev", "test"):
        cases, queries, review_cases = [], [], []
        split_cases = [c for c in source.cases if c.split == split]
        if not split_cases:
            continue
        support_lengths, distractor_lengths, query_lengths = [], [], []
        for source_case in split_cases:
            sid = source_case.source_case_id
            cid = opaque_id("c", sid, "")
            passage_ids = {
                m.record_id: opaque_id("p", sid, m.record_id) for m in source_case.messages
            }
            passages = [
                Passage(passage_id=passage_ids[m.record_id], text=m.text)
                for m in source_case.messages
            ]
            cases.append(Case(case_id=cid, passages=passages))
            review_decisions = []
            support_records = {s for d in source_case.decisions for s in d.support_record_ids}
            for message, passage in zip(source_case.messages, passages, strict=True):
                author["passages"].append(
                    {
                        "passage_id": passage.passage_id,
                        "case_id": cid,
                        "kind": message.kind,
                        "source_case_id": sid,
                        "source_record_id": message.record_id,
                    }
                )
                lengths = (
                    support_lengths if message.record_id in support_records else distractor_lengths
                )
                lengths.append(len(TOKEN.findall(message.text)))
            for decision in source_case.decisions:
                did = opaque_id("d", sid, decision.decision_id)
                qids = {
                    style: opaque_id("q", sid, decision.decision_id + "/" + style)
                    for style in STYLES
                }
                for style in STYLES:
                    text = getattr(decision, style)
                    queries.append(Query(query_id=qids[style], case_id=cid, text=text))
                    query_lengths.append(len(TOKEN.findall(text)))
                review_decisions.append(
                    ReviewDecision(
                        decision_id=did,
                        operational_query_id=qids["operational"],
                        ordinary_query_id=qids["ordinary"],
                        operational=decision.operational,
                        ordinary=decision.ordinary,
                    )
                )
                author["decisions"].append(
                    {
                        "decision_id": did,
                        "case_id": cid,
                        "source_case_id": sid,
                        "source_decision_id": decision.decision_id,
                        "support_ids": [passage_ids[r] for r in decision.support_record_ids],
                        "reason": decision.reason,
                    }
                )
            review_cases.append(
                ReviewCase(case_id=cid, passages=passages, decisions=review_decisions)
            )
            collection["incidents"].append(
                {
                    "case_id": cid,
                    "source_case_id": sid,
                    "split": split,
                    "family": source_case.family,
                    "target_request": source_case.target_request,
                    "passage_ids": [p.passage_id for p in passages],
                    "decision_ids": [d.decision_id for d in review_decisions],
                }
            )
        bundle = PublicBundle(cases=cases, queries=queries)
        payload = _json_bytes(bundle.model_dump())
        (out / f"public-{split}.json").write_bytes(payload)
        digest = sha256(payload).hexdigest()
        packet = ReviewPacket(public_sha256=digest, cases=review_cases)
        (out / f"review-{split}.json").write_bytes(_json_bytes(packet.model_dump()))
        collection["splits"][split] = {
            "cases": len(cases),
            "passages": sum(len(c.passages) for c in cases),
            "decisions": 2 * len(cases),
            "queries": len(queries),
            "families": dict(Counter(c.family for c in split_cases)),
            "public_sha256": digest,
            "public_digest": bundle.digest(),
            "token_lengths": {
                "support": _distribution(support_lengths),
                "distractor": _distribution(distractor_lengths),
                "queries": _distribution(query_lengths),
            },
        }
    (out / "collection.json").write_bytes(_json_bytes(collection))
    (out / "author-key.json").write_bytes(_json_bytes(author))
    return collection


def _unique_index(items: list, key: str, description: str) -> dict:
    result = {}
    for item in items:
        value = item[key] if isinstance(item, dict) else getattr(item, key)
        if value in result:
            raise ValueError(f"Duplicate {description}: {value}")
        result[value] = item
    return result


def _validate_inputs(public, packet, adjudication, run, author_key, public_sha256):
    if packet.public_sha256 != public_sha256 or adjudication.public_sha256 != public_sha256:
        raise ValueError("Public file SHA256 mismatch")
    if run.public_digest != public.digest():
        raise ValueError("Ranking public_digest mismatch")
    cases = {c.case_id: c for c in public.cases}
    queries = {q.query_id: q for q in public.queries}
    pids = [p.passage_id for c in public.cases for p in c.passages]
    if len(set(pids)) != len(pids):
        raise ValueError("Duplicate public passage IDs across cases")
    packet_cases = _unique_index(packet.cases, "case_id", "packet case")
    if packet_cases.keys() != cases.keys():
        raise ValueError("Packet must cover every public case exactly once")
    decisions = {}
    seen_queries = set()
    for case_id, case in packet_cases.items():
        if len(cases[case_id].passages) != 12:
            raise ValueError("Each paired audit case requires exactly twelve passages")
        if case.passages != cases[case_id].passages or len(case.decisions) != 2:
            raise ValueError("Packet passages/order or paired decision count mismatch")
        for decision in case.decisions:
            if decision.decision_id in decisions:
                raise ValueError("Duplicate packet decision ID")
            decisions[decision.decision_id] = (case_id, decision)
            for style in STYLES:
                qid = getattr(decision, style + "_query_id")
                if qid in seen_queries or qid not in queries:
                    raise ValueError("Duplicate or unknown packet query ID")
                if queries[qid].case_id != case_id or queries[qid].text != getattr(decision, style):
                    raise ValueError("Packet query does not match public query")
                seen_queries.add(qid)
    if seen_queries != queries.keys():
        raise ValueError("Packet must map every public query")
    labels = _unique_index(adjudication.decisions, "decision_id", "adjudicated decision")
    if labels.keys() != decisions.keys():
        raise ValueError("Adjudication must cover every decision exactly once")
    for did, label in labels.items():
        cid, decision = decisions[did]
        if (
            label.case_id != cid
            or label.operational_query_id != decision.operational_query_id
            or label.ordinary_query_id != decision.ordinary_query_id
        ):
            raise ValueError("Adjudication case/query mapping mismatch")
        if not set(label.sufficient_ids) <= {p.passage_id for p in cases[cid].passages}:
            raise ValueError("Adjudication cites passage outside its case")
    for case in packet_cases.values():
        paired = [set(labels[d.decision_id].sufficient_ids) for d in case.decisions]
        if paired[0] & paired[1]:
            raise ValueError("Adjudicated paired supports must be disjoint")
    rankings = {}
    for ranking in run.rankings:
        key = ranking.query_id, ranking.method
        if key in rankings or ranking.query_id not in queries:
            raise ValueError("Duplicate ranking or unknown query")
        pids = [p.passage_id for p in ranking.passages]
        valid = {p.passage_id for p in cases[queries[ranking.query_id].case_id].passages}
        if len(pids) != min(REVIEW_BUDGET, len(valid)) or len(set(pids)) != len(pids):
            raise ValueError("Rankings require exactly five distinct passages")
        if not set(pids) <= valid or not all(math.isfinite(p.score) for p in ranking.passages):
            raise ValueError("Invalid ranked passage or nonfinite score")
        rankings[key] = pids
    if rankings.keys() != {(qid, method) for qid in queries for method in METHODS}:
        raise ValueError("Rankings must cover every query and original method")
    authors = _unique_index(author_key["decisions"], "decision_id", "author decision")
    authored_passages = _unique_index(author_key["passages"], "passage_id", "author passage")
    for did, (cid, _) in decisions.items():
        if did not in authors or authors[did]["case_id"] != cid:
            raise ValueError("Author key missing decision or wrong case")
        supports = authors[did]["support_ids"]
        if not supports or len(set(supports)) != len(supports):
            raise ValueError("Invalid author support IDs")
        if not set(supports) <= {p.passage_id for p in cases[cid].passages}:
            raise ValueError("Author support outside case")
    for cid, case in cases.items():
        supports = [set(authors[d.decision_id]["support_ids"]) for d in packet_cases[cid].decisions]
        if supports[0] & supports[1]:
            raise ValueError("Author paired supports must be disjoint")
        for passage in case.passages:
            item = authored_passages.get(passage.passage_id)
            if item is None or item["case_id"] != cid or not isinstance(item.get("kind"), str):
                raise ValueError("Author passage metadata incomplete")
    return decisions, labels, rankings, authors, authored_passages


def expected_tied(scores: dict[str, float], sufficient: set[str]) -> dict:
    """Exact first-relevant RR/Hit with uniform permutations within score ties."""
    if not sufficient:
        return {"expected_mrr_at_5": 0.0, "expected_hit_at_5": 0.0}
    if not sufficient <= scores.keys() or not all(math.isfinite(s) for s in scores.values()):
        raise ValueError("Invalid score universe")
    first_score = max(scores[pid] for pid in sufficient)
    bucket = {pid for pid, score in scores.items() if score == first_score}
    offset = sum(score > first_score for score in scores.values())
    return first_gold_bucket(len(bucket), len(bucket & sufficient), offset)


def incident_bootstrap(
    rows: list[dict], draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED
) -> dict:
    """Average paired task deltas inside incidents before resampling incidents."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["case_id"]].append(row["delta"])
    means = np.array([mean(groups[cid]) for cid in sorted(groups)])
    if not len(means):
        return {"n_incidents": 0, "n_tasks": 0, "mean_delta": None, "ci95": None}
    rng = np.random.default_rng(seed)
    samples = means[rng.integers(0, len(means), size=(draws, len(means)))].mean(axis=1)
    return {
        "n_incidents": len(means),
        "n_tasks": len(rows),
        "mean_delta": float(means.mean()),
        "ci95": [float(v) for v in np.quantile(samples, [0.025, 0.975])],
        "draws": draws,
        "seed": seed,
        "incident_task_counts": {cid: len(groups[cid]) for cid in sorted(groups)},
    }


def control_scores(passages: list[Passage], text: str) -> dict[str, dict[str, float]]:
    request_ids = {s.casefold() for s in REQUEST_ID.findall(text)}
    opaque = {pid: i for i, pid in enumerate(sorted(p.passage_id for p in passages))}
    scores = {name: {} for name in CONTROLS}
    for i, passage in enumerate(passages):
        pid, lowered = passage.passage_id, passage.text.casefold()
        scores["longest"][pid] = len(TOKEN.findall(passage.text))
        scores["request_id_overlap"][pid] = len(
            request_ids & {s.casefold() for s in REQUEST_ID.findall(passage.text)}
        )
        scores["causal_cues"][pid] = sum(
            len(re.findall(r"(?<!\w)" + re.escape(cue) + r"(?!\w)", lowered)) for cue in CAUSAL_CUES
        )
        scores["source_order"][pid] = -i
        scores["opaque_id_order"][pid] = -opaque[pid]
        scores["uniform_random"][pid] = 0.0
    return scores


def _incident_mean(rows: list[dict], metric: str) -> float | None:
    groups = defaultdict(list)
    for row in rows:
        groups[row["case_id"]].append(row[metric])
    return mean(mean(values) for values in groups.values()) if groups else None


def _rank_metrics(order, sufficient):
    rank = next((i for i, pid in enumerate(order[:5], 1) if pid in sufficient), None)
    return {
        "first_sufficient_rank": rank,
        "mrr_at_5": 1 / rank if rank else 0.0,
        "hit_at_5": float(rank is not None),
        "top1_correct": order[0] in sufficient,
    }


def _error_kind(pid, did, cid, authors, authored_passages):
    if any(
        d["case_id"] == cid and other != did and pid in d["support_ids"]
        for other, d in authors.items()
    ):
        return "wrong_decision"
    kind = authored_passages[pid]["kind"].casefold().replace("-", "_").replace(" ", "_")
    if "wrong_request" in kind or "other_request" in kind:
        return "wrong_request"
    if "decision" in kind or kind in {"support_a", "support_b", "support"}:
        return "wrong_decision"
    if "request" in kind:
        return "wrong_request"
    if "symptom" in kind or "outcome" in kind:
        return "symptom"
    return "context"


def score(
    public: PublicBundle,
    packet: ReviewPacket,
    adjudication: Adjudication,
    run: Run,
    author_key: dict,
    public_sha256: str,
) -> dict:
    decisions, labels, rankings, authors, authored_passages = _validate_inputs(
        public, packet, adjudication, run, author_key, public_sha256
    )
    cases = {c.case_id: c for c in public.cases}
    queries = {q.query_id: q for q in public.queries}
    rows, excluded = [], []
    for did, (cid, decision) in decisions.items():
        label = labels[did]
        if label.status != "answerable":
            excluded.append(
                {
                    "decision_id": did,
                    "case_id": cid,
                    "status": label.status,
                    "query_ids": [getattr(decision, s + "_query_id") for s in STYLES],
                    "reason": label.reason,
                }
            )
            continue
        sufficient = set(label.sufficient_ids)
        for style in STYLES:
            qid = getattr(decision, style + "_query_id")
            scores = control_scores(cases[cid].passages, queries[qid].text)
            for method in (*METHODS, *CONTROLS):
                if method in METHODS:
                    order = rankings[qid, method]
                else:
                    order = sorted(scores[method], key=lambda pid: (-scores[method][pid], pid))
                metrics = _rank_metrics(order, sufficient)
                row = {
                    "query_id": qid,
                    "case_id": cid,
                    "decision_id": did,
                    "wording": style,
                    "method": method,
                    "top1_passage_id": order[0],
                    "top1_class": "sufficient"
                    if metrics["top1_correct"]
                    else _error_kind(order[0], did, cid, authors, authored_passages),
                    **metrics,
                }
                if method in CONTROLS:
                    row.update(expected_tied(scores[method], sufficient))
                    row["tied_top1_ids"] = sorted(
                        pid
                        for pid, value in scores[method].items()
                        if value == max(scores[method].values())
                    )
                rows.append(row)
    summaries, paired, both = [], [], []
    for style in STYLES:
        for method in (*METHODS, *CONTROLS):
            group = [r for r in rows if r["wording"] == style and r["method"] == method]
            control = method in CONTROLS
            failures = sorted(
                (r for r in group if not r["top1_correct"]), key=lambda r: r["query_id"]
            )
            summaries.append(
                {
                    "wording": style,
                    "method": method,
                    "n_tasks": len(group),
                    "n_incidents": len({r["case_id"] for r in group}),
                    "reference": "exact uniform within-tie expectation"
                    if control
                    else "frozen ranking",
                    "aggregation": "Equal incident means of eligible decision tasks",
                    "mrr_at_5": _incident_mean(
                        group, "expected_mrr_at_5" if control else "mrr_at_5"
                    ),
                    "hit_at_5": _incident_mean(
                        group, "expected_hit_at_5" if control else "hit_at_5"
                    ),
                    "task_mean_mrr_at_5": mean(
                        r["expected_mrr_at_5" if control else "mrr_at_5"] for r in group
                    )
                    if group
                    else None,
                    "task_mean_hit_at_5": mean(
                        r["expected_hit_at_5" if control else "hit_at_5"] for r in group
                    )
                    if group
                    else None,
                    "deterministic_mrr_at_5": _incident_mean(group, "mrr_at_5"),
                    "deterministic_hit_at_5": _incident_mean(group, "hit_at_5"),
                    "deterministic_top1_error_counts": dict(
                        Counter(r["top1_class"] for r in failures)
                    ),
                    "representative_failure_query_id": failures[0]["query_id"]
                    if failures
                    else None,
                    "representative_miss_at_5_query_id": next(
                        (r["query_id"] for r in failures if not r["hit_at_5"]), None
                    ),
                }
            )
            incident_groups = defaultdict(list)
            for row in group:
                incident_groups[row["case_id"]].append(row)
            complete = [rs for rs in incident_groups.values() if len(rs) == 2]
            entry = {
                "wording": style,
                "method": method,
                "n_complete_incidents": len(complete),
                "deterministic_both_top1_correct_fraction": mean(
                    all(r["top1_correct"] for r in rs) for rs in complete
                )
                if complete
                else None,
            }
            # A query-blind permutation picks one common top passage, which cannot
            # support both distinct, disjoint decisions. The same draw is shared.
            if method in CONTROLS:
                disjoint = all(
                    not (
                        set(labels[rs[0]["decision_id"]].sufficient_ids)
                        & set(labels[rs[1]["decision_id"]].sufficient_ids)
                    )
                    for rs in complete
                )
                shared_top_tiers = all(
                    rs[0]["tied_top1_ids"] == rs[1]["tied_top1_ids"] for rs in complete
                )
                entry["shared_top_tier_pairs"] = sum(
                    rs[0]["tied_top1_ids"] == rs[1]["tied_top1_ids"] for rs in complete
                )
                entry["shared_order_expected_both_top1_fraction"] = (
                    0.0 if complete and disjoint and shared_top_tiers else None
                )
            both.append(entry)
        indexed = {(r["query_id"], r["method"]): r for r in rows if r["wording"] == style}
        for baseline in ("bm25", "bge"):
            deltas = [
                {
                    "case_id": r["case_id"],
                    "delta": r["mrr_at_5"] - indexed[r["query_id"], baseline]["mrr_at_5"],
                }
                for r in rows
                if r["wording"] == style and r["method"] == "hybrid"
            ]
            paired.append(
                {
                    "wording": style,
                    "contrast": "hybrid-" + baseline,
                    "metric": "mrr_at_5",
                    "wins": sum(r["delta"] > 0 for r in deltas),
                    "losses": sum(r["delta"] < 0 for r in deltas),
                    "ties": sum(r["delta"] == 0 for r in deltas),
                    **incident_bootstrap(deltas),
                }
            )
    blind_bounds = {}
    for cid in cases:
        eligible = [d for d in labels.values() if d.case_id == cid and d.status == "answerable"]
        if eligible:
            blind_bounds[cid] = 0.75 if len(eligible) == 2 else 1.0
    blind_contrasts = []
    for style in STYLES:
        for method in METHODS:
            differences = [
                {"case_id": r["case_id"], "delta": r["mrr_at_5"] - blind_bounds[r["case_id"]]}
                for r in rows
                if r["wording"] == style and r["method"] == method
            ]
            blind_contrasts.append(
                {
                    "wording": style,
                    "method": method,
                    **incident_bootstrap(differences),
                }
            )
    return {
        "analysis": "prospective_ai_only_paired_flood",
        "public_sha256": public_sha256,
        "public_digest": public.digest(),
        "method_names": {"hybrid": "equal-weight RRF"},
        "primary_wording": "ordinary",
        "secondary_wording": "operational",
        "counts": {
            "incidents": len(cases),
            "decisions": len(decisions),
            "queries": len(queries),
            "status": dict(Counter(d.status for d in labels.values())),
            "eligible_decisions": sum(d.status == "answerable" for d in labels.values()),
            "eligible_queries": 2 * sum(d.status == "answerable" for d in labels.values()),
        },
        "exclusions": excluded,
        "summary": summaries,
        "paired_contrasts": paired,
        "query_blind_oracle_bound": {
            "mrr_at_5": mean(blind_bounds.values()) if blind_bounds else None,
            "per_incident": blind_bounds,
            "derivation": (
                "For two disjoint support sets and one shared ranking, the first sufficient "
                "ranks are at best 1 and 2, giving mean RR <= 0.75. A lone eligible decision "
                "has bound 1. This is an oracle upper bound, not a runnable baseline."
            ),
            "method_minus_bound": blind_contrasts,
        },
        "both_decisions_top1": both,
        "queries": rows,
        "controls": {
            "token_regex": TOKEN.pattern,
            "request_id_regex": REQUEST_ID.pattern,
            "causal_cues": list(CAUSAL_CUES),
            "causal_count": "case-insensitive whole-phrase occurrences; no weighting",
            "ties": (
                "Exact uniform within-score-tier expected MRR/Hit is primary; "
                "deterministic ties use passage_id ascending diagnostically."
            ),
            "uniform_random": (
                "All candidates tied; one shared permutation for both decisions in an incident."
            ),
            "opaque_order_check": (
                "Opaque ID order is ascending ID, has no ties, and is an order diagnostic; "
                "hashed IDs are not evidence of random sampling."
            ),
            "source_order": "Original source message order; no ties.",
            "both_top1": (
                "Query-blind shared orders cannot choose disjoint supports first "
                "for both decisions."
            ),
        },
        "error_taxonomy": (
            "Authored metadata, not independently validated error labels: other-decision support "
            "overrides kind as wrong_decision; wrong_request/other_request kinds "
            "map wrong_request, "
            "then decision/support kinds map wrong_decision, then remaining request kinds "
            "map wrong_request, symptom/outcome kinds symptom, "
            "all others context."
        ),
        "inclusion": (
            "Only answerable decisions enter MRR/Hit; excluded and no_support decisions "
            "exclude both wordings and are counted separately. No performance-based filtering."
        ),
        "uncertainty": (
            "Paired task deltas averaged within each incident before 10,000 incident-bootstrap "
            "draws, seed 7601; percentile 95% intervals. Query variants are not independent "
            "observations. Intervals describe this conditional AI-authored collection, "
            "not independent authors or a real-world sampling population."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--source", type=Path, required=True)
    prepare_parser.add_argument("--out", type=Path, required=True)
    score_parser = commands.add_parser("score")
    for name in ("public", "packet", "adjudication", "rankings", "author-key", "out"):
        score_parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source, args.out)
        return
    raw = args.public.read_bytes()
    result = score(
        PublicBundle.model_validate_json(raw),
        ReviewPacket.model_validate_json(args.packet.read_bytes()),
        Adjudication.model_validate_json(args.adjudication.read_bytes()),
        Run.model_validate_json(args.rankings.read_bytes()),
        json.loads(args.author_key.read_bytes()),
        sha256(raw).hexdigest(),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(_json_bytes(result))


if __name__ == "__main__":
    main()
