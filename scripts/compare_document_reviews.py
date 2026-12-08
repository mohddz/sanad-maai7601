"""Validate complete blinded matrices and preserve all disagreement for adjudication."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path


def index_review(packet, review):
    pids = [p["passage_id"] for p in packet["passages"]]
    qids = [q["query_id"] for q in packet["questions"]]
    if review["public_sha256"] != packet["public_sha256"] or review["passage_ids"] != pids:
        raise ValueError("Review public identity or passage order differs")
    indexed = {}
    for row in review["queries"]:
        qid = row["query_id"]
        if qid not in qids or qid in indexed:
            raise ValueError("Duplicate or unknown query")
        labels = row["labels"]
        if (
            not isinstance(labels, list)
            or len(labels) != len(pids)
            or set(labels) - {"S", "I", "A"}
        ):
            raise ValueError("Incomplete or invalid label matrix row")
        expected = {pid for pid, label in zip(pids, labels, strict=True) if label in {"S", "A"}}
        rationales = {}
        for rationale in row["rationales"]:
            pid = rationale["passage_id"]
            if pid not in pids or pid in rationales:
                raise ValueError("Duplicate or unknown rationale passage")
            if rationale["label"] != labels[pids.index(pid)] or not rationale["rationale"].strip():
                raise ValueError("Rationale label or text invalid")
            rationales[pid] = rationale
        if not expected <= rationales.keys():
            raise ValueError("Every sufficient or ambiguous label needs a rationale")
        for issue in row["issues"]:
            if issue["severity"] not in {"low", "medium", "high"} or not issue["issue"].strip():
                raise ValueError("Invalid query issue")
        indexed[qid] = {
            "labels": dict(zip(pids, labels, strict=True)),
            "rationales": rationales,
            "issues": row["issues"],
        }
    if set(indexed) != set(qids):
        raise ValueError("Review must cover every query exactly once")
    return indexed


def compare(packet, left, right):
    a, b = index_review(packet, left), index_review(packet, right)
    pids = [p["passage_id"] for p in packet["passages"]]
    disagreements, issues, draft = [], [], []
    for question in packet["questions"]:
        qid = question["query_id"]
        different = [pid for pid in pids if a[qid]["labels"][pid] != b[qid]["labels"][pid]]
        for pid in different:
            disagreements.append(
                {
                    "query_id": qid,
                    "passage_id": pid,
                    "left": a[qid]["labels"][pid],
                    "right": b[qid]["labels"][pid],
                    "left_rationale": a[qid]["rationales"].get(pid),
                    "right_rationale": b[qid]["rationales"].get(pid),
                }
            )
        flagged = a[qid]["issues"] + b[qid]["issues"]
        issues.extend({"query_id": qid, **issue} for issue in flagged)
        ambiguous = any(
            a[qid]["labels"][pid] == "A" or b[qid]["labels"][pid] == "A" for pid in pids
        )
        positive = [pid for pid in pids if a[qid]["labels"][pid] == b[qid]["labels"][pid] == "S"]
        draft.append(
            {
                "query_id": qid,
                "status": "needs_review"
                if different or ambiguous or flagged
                else ("answerable" if positive else "no_support"),
                "sufficient_ids": positive,
                "reason": "DRAFT: adjudicator must inspect scope and positive/ambiguous evidence.",
            }
        )
    total = len(packet["questions"]) * len(pids)
    counts = [
        dict(Counter(label for row in x.values() for label in row["labels"].values()))
        for x in (a, b)
    ]
    result = {
        "public_sha256": packet["public_sha256"],
        "pairs_per_reviewer": total,
        "agreement_pairs": total - len(disagreements),
        "label_counts": counts,
        "disagreements": disagreements,
        "query_issues": issues,
        "limitation": "AI consistency check, not human validation or reliability.",
    }
    return result, {
        "public_sha256": packet["public_sha256"],
        "queries": draft,
        "status": "draft_requires_adjudication",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "left", "right", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    comparison, draft = compare(
        *[json.loads(p.read_text()) for p in (args.packet, args.left, args.right)]
    )
    comparison["raw_review_sha256"] = {
        p.name: sha256(p.read_bytes()).hexdigest() for p in (args.left, args.right)
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in (("comparison.json", comparison), ("labels-draft.json", draft)):
        (args.out / name).write_text(json.dumps(value, indent=2) + "\n")


if __name__ == "__main__":
    main()
