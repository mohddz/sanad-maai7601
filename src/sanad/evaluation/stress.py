"""Prospective AI-only stress scoring with explicit operational-ID controls.

The legacy pilot scorer and freeze remain unchanged. This wrapper recognizes
hyphenated request IDs and adds descriptive wording/base-incident denominators.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from sanad.evaluation.diagnostics import expected_random
from sanad.evaluation.pilot import PilotLabels, score_pilot
from sanad.public import PublicBundle
from sanad.retrieval import REVIEW_BUDGET, Run

STRESS_OPERATIONAL_ID = re.compile(r"(?<!\w)[a-z]+-?\d+(?!\w)", re.IGNORECASE)


def _ids(text: str) -> set[str]:
    return {match.casefold() for match in STRESS_OPERATIONAL_ID.findall(text)}


def _metadata_index(public: PublicBundle, metadata: dict) -> dict[str, tuple[str, str]]:
    queries = {query.query_id: query for query in public.queries}
    index: dict[str, tuple[str, str]] = {}
    incidents = metadata.get("incidents")
    if not isinstance(incidents, list):
        raise ValueError("Metadata must contain incidents")
    for incident in incidents:
        base = incident.get("base_incident_id")
        case_id = incident.get("case_id")
        if not isinstance(base, str) or not base or not isinstance(case_id, str):
            raise ValueError("Metadata incident must name a base incident and case")
        variants = incident.get("query_variants")
        if not isinstance(variants, list) or not variants:
            raise ValueError("Metadata incident must contain query variants")
        for variant in variants:
            query_id, wording = variant.get("query_id"), variant.get("wording")
            if query_id not in queries or query_id in index:
                raise ValueError("Metadata must map each public query exactly once")
            if queries[query_id].case_id != case_id:
                raise ValueError("Metadata case does not match public query")
            if not isinstance(wording, str) or not wording:
                raise ValueError("Metadata wording must be a nonempty string")
            if "text" in variant and variant["text"] != queries[query_id].text:
                raise ValueError("Metadata query text does not match public query")
            index[query_id] = base, wording
    if set(index) != set(queries):
        raise ValueError("Metadata must map every public query")
    return index


def score_stress(
    public: PublicBundle, labels: PilotLabels, run: Run, collection_metadata: dict
) -> dict:
    """Retain pilot inclusion policy, correct ID control and add wording summaries."""
    metadata = _metadata_index(public, collection_metadata)
    result = score_pilot(public, labels, run)
    cases = {case.case_id: case.passages for case in public.cases}
    queries = {query.query_id: query for query in public.queries}
    sufficient: dict[str, set[str]] = defaultdict(set)
    for item in labels.items:
        if item.label == "sufficient":
            sufficient[item.query_id].add(item.passage_id)
    grouped: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    eligible_ids = set()
    id_metrics = []
    for row in result["queries"]:
        query_id = row["query_id"]
        eligible_ids.add(query_id)
        query = queries[query_id]
        query_ids = _ids(query.text)
        overlap = {p.passage_id: len(query_ids & _ids(p.text)) for p in cases[query.case_id]}
        order = sorted(overlap, key=lambda pid: (-overlap[pid], pid))[:REVIEW_BUDGET]
        rank = next((i for i, pid in enumerate(order, 1) if pid in sufficient[query_id]), None)
        row["first_sufficient_rank"]["operational_id_overlap"] = rank
        row["base_incident_id"], row["wording"] = metadata[query_id]
        for method, first_rank in row["first_sufficient_rank"].items():
            metrics = {
                "mrr_at_5": 1 / first_rank if first_rank else 0.0,
                "hit_at_5": float(first_rank is not None),
            }
            grouped[method, row["wording"]].append(metrics)
            if method == "operational_id_overlap":
                id_metrics.append(metrics)
        grouped["uniform_random_expected", row["wording"]].append(
            expected_random(row["candidate_count"], row["sufficient_count"])
        )
    for row in result["summary"]:
        if row["method"] == "operational_id_overlap":
            row.update(
                {
                    "n": len(id_metrics),
                    "mrr_at_5": mean(m["mrr_at_5"] for m in id_metrics) if id_metrics else None,
                    "hit_at_5": mean(m["hit_at_5"] for m in id_metrics) if id_metrics else None,
                }
            )
    result["analysis"] = "ai_only_prospective_stress_collection"
    result["status"] = (
        "Small AI-only prospective stress collection; descriptive findings, "
        "not independent human or real-world validation."
    )
    result["controls"]["operational_ids"] = (
        "Case-insensitive letter prefix, optional hyphen, digits with word boundaries; "
        "distinct shared query/passage IDs, ties by opaque passage ID ascending"
    )
    result["legacy_id_control"] = (
        "Legacy pilot_run artifacts retain their original nonhyphen regex; "
        "this summary replaces that control without changing other scores or exclusions."
    )
    methods = [row["method"] for row in result["summary"]]
    wordings = sorted({wording for _, wording in metadata.values()})
    result["wording_summary"] = [
        {
            "method": method,
            "wording": wording,
            "n": len(grouped[method, wording]),
            "mrr_at_5": mean(m["mrr_at_5"] for m in grouped[method, wording])
            if grouped[method, wording]
            else None,
            "hit_at_5": mean(m["hit_at_5"] for m in grouped[method, wording])
            if grouped[method, wording]
            else None,
        }
        for method in methods
        for wording in wordings
    ]
    result["independent_incident_counts"] = {
        "total": len({base for base, _ in metadata.values()}),
        "eligible": len({metadata[qid][0] for qid in eligible_ids}),
        "by_wording": [
            {
                "wording": wording,
                "total_questions": sum(w == wording for _, w in metadata.values()),
                "eligible_questions": sum(metadata[qid][1] == wording for qid in eligible_ids),
                "total_base_incidents": len(
                    {base for base, w in metadata.values() if w == wording}
                ),
                "eligible_base_incidents": len(
                    {metadata[qid][0] for qid in eligible_ids if metadata[qid][1] == wording}
                ),
            }
            for wording in wordings
        ],
        "unit": "Unique base_incident_id; question variants are not independent incidents",
    }
    result["uncertainty"] = "No confidence intervals for this small AI-only stress collection."
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("public", "labels", "rankings", "metadata", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    public = PublicBundle.model_validate_json(args.public.read_text(encoding="utf-8"))
    labels = PilotLabels.model_validate_json(args.labels.read_text(encoding="utf-8"))
    run = Run.model_validate_json(args.rankings.read_text(encoding="utf-8"))
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    result = score_stress(public, labels, run, metadata)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
