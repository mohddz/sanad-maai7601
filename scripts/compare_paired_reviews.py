"""Validate complete blinded reviews and draft decisions for explicit adjudication.

No rankings or author expectations enter this comparison. A draft with flagged
questions must be reviewed, not silently treated as a finished gold file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def compare(packet: dict, left: dict, right: dict) -> tuple[dict, dict]:
    expected = {
        (decision["decision_id"], passage["passage_id"])
        for case in packet["cases"]
        for decision in case["decisions"]
        for passage in case["passages"]
    }
    indexed = []
    for review in (left, right):
        if review["public_sha256"] != packet["public_sha256"]:
            raise ValueError("Reviewer did not identify the assigned public file")
        rows = review["judgments"]
        values = {(r["decision_id"], r["passage_id"]): r for r in rows}
        if len(values) != len(rows) or set(values) != expected:
            raise ValueError("Duplicate, missing or unexpected judgment pairs")
        if any(
            r["label"] not in {"sufficient", "insufficient", "ambiguous"}
            or not r["rationale"].strip()
            for r in rows
        ):
            raise ValueError("Invalid label or empty rationale")
        indexed.append(values)
    disagreements = [
        {
            "decision_id": key[0],
            "passage_id": key[1],
            "left": indexed[0][key],
            "right": indexed[1][key],
        }
        for key in sorted(expected)
        if indexed[0][key]["label"] != indexed[1][key]["label"]
    ]
    issues = left.get("query_issues", []) + right.get("query_issues", [])
    decision_ids = {d["decision_id"] for c in packet["cases"] for d in c["decisions"]}
    if any(issue.get("decision_id") not in decision_ids for issue in issues):
        raise ValueError("Query issue references an unknown decision")
    unresolved = {d["decision_id"] for d in disagreements}
    unresolved.update(
        issue["decision_id"] for issue in issues if issue["severity"] in {"medium", "high"}
    )
    decisions = []
    for case in packet["cases"]:
        for decision in case["decisions"]:
            did = decision["decision_id"]
            positives = [
                p["passage_id"]
                for p in case["passages"]
                if indexed[0][(did, p["passage_id"])]["label"] == "sufficient"
            ]
            ambiguous = any(
                indexed[i][(did, p["passage_id"])]["label"] == "ambiguous"
                for i in (0, 1)
                for p in case["passages"]
            )
            needs_review = did in unresolved or ambiguous
            decisions.append(
                {
                    "decision_id": did,
                    "case_id": case["case_id"],
                    "operational_query_id": decision["operational_query_id"],
                    "ordinary_query_id": decision["ordinary_query_id"],
                    "status": "needs_review"
                    if needs_review
                    else ("answerable" if positives else "no_support"),
                    "sufficient_ids": positives,
                    "reason": "DRAFT: inspect raw reviews and public wording before finalizing."
                    if needs_review
                    else "Both blinded AI reviews agree; adjudicator must confirm scope.",
                }
            )
    comparison = {
        "public_sha256": packet["public_sha256"],
        "pairs": len(expected),
        "agreement_pairs": len(expected) - len(disagreements),
        "label_counts": [dict(Counter(r["label"] for r in x.values())) for x in indexed],
        "disagreements": disagreements,
        "query_issues": issues,
        "limitation": "Agreement between AI sessions is not human validation or label reliability.",
    }
    draft = {
        "public_sha256": packet["public_sha256"],
        "decisions": decisions,
        "status": "draft_requires_adjudicator_review",
    }
    return comparison, draft


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    comparison, draft = compare(
        *[json.loads(p.read_text()) for p in (args.packet, args.left, args.right)]
    )
    comparison["review_hashes"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.left, args.right)
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in (("comparison.json", comparison), ("adjudication-draft.json", draft)):
        (args.out / name).write_text(json.dumps(value, indent=2) + "\n")


if __name__ == "__main__":
    main()
