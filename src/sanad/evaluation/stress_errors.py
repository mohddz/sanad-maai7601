"""Post hoc structural top-one error counts; no semantic cause taxonomy implied."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from sanad.evaluation.pilot import PilotLabels
from sanad.evaluation.stress import _ids, score_stress
from sanad.public import PublicBundle
from sanad.retrieval import Run


def summarize_errors(public: PublicBundle, labels: PilotLabels, run: Run, metadata: dict) -> dict:
    scored = score_stress(public, labels, run, metadata)
    eligible = {row["query_id"]: row["wording"] for row in scored["queries"]}
    queries = {query.query_id: query for query in public.queries}
    passages = {
        case.case_id: {p.passage_id: p.text for p in case.passages} for case in public.cases
    }
    sufficient = defaultdict(set)
    for item in labels.items:
        if item.label == "sufficient":
            sufficient[item.query_id].add(item.passage_id)
    counts = defaultdict(Counter)
    for ranking in run.rankings:
        qid = ranking.query_id
        if qid not in eligible:
            continue
        top = ranking.passages[0].passage_id
        if top in sufficient[qid]:
            category = "sufficient_at_rank_one"
        else:
            query = queries[qid]
            shared = _ids(query.text) & _ids(passages[query.case_id][top])
            category = "insufficient_with_target_id" if shared else "insufficient_without_target_id"
        counts[ranking.method, eligible[qid]][category] += 1
    categories = (
        "sufficient_at_rank_one",
        "insufficient_with_target_id",
        "insufficient_without_target_id",
    )
    return {
        "status": "Post hoc structural top-one audit, not a semantic error taxonomy or new test",
        "public_digest": public.digest(),
        "interpretation": (
            "Target-ID overlap cannot establish an explanation. The two insufficient "
            "categories do not distinguish wrong causes, symptoms or wrong requests."
        ),
        "rows": [
            {
                "method": method,
                "wording": wording,
                "n": sum(row.values()),
                **{category: row[category] for category in categories},
            }
            for (method, wording), row in sorted(counts.items())
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("public", "labels", "rankings", "metadata", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = summarize_errors(
        PublicBundle.model_validate_json(args.public.read_bytes()),
        PilotLabels.model_validate_json(args.labels.read_bytes()),
        Run.model_validate_json(args.rankings.read_bytes()),
        json.loads(args.metadata.read_text()),
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
