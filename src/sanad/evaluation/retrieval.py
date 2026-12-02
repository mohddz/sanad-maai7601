"""Join frozen predictions to gold judgments and calculate retrieval metrics."""

from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from sanad.benchmark import GoldBundle
from sanad.retrieval import REVIEW_BUDGET, Run


def score_run(run: Run, gold: GoldBundle) -> dict:
    if run.public_digest != gold.public_digest:
        raise ValueError("Rankings and judgments refer to different public data")
    labels = {label.query_id: label for label in gold.judgments}
    per_slice = defaultdict(list)
    query_scores = []
    seen = defaultdict(set)
    for row in run.rankings:
        if row.query_id in seen[row.method]:
            raise ValueError("Duplicate ranking for a query and method")
        seen[row.method].add(row.query_id)
        label = labels[row.query_id]
        ids = [p.passage_id for p in row.passages]
        if len(ids) != len(set(ids)) or len(ids) > REVIEW_BUDGET:
            raise ValueError("Rankings must include at most five distinct passages")
        if not label.sufficient:
            continue  # documented qualitative slice where the evidence was removed
        rank = next((i for i, passage in enumerate(ids, 1) if passage in label.sufficient), None)
        rr = 1 / rank if rank is not None else 0.0
        query_scores.append(
            {
                "method": row.method,
                "query_id": row.query_id,
                "incident": label.incident,
                "condition": label.condition,
                "wording": label.wording,
                "first_sufficient_rank": rank,
                "rr_at_5": rr,
            }
        )
        per_slice[row.method, label.wording].append(rr)
    if not seen or any(query_ids != set(labels) for query_ids in seen.values()):
        raise ValueError("Each method must score the entire split")
    summary = [
        {
            "method": m,
            "wording": w,
            "n": len(rrs),
            "mrr_at_5": mean(rrs),
            "hit_at_5": mean(rr > 0 for rr in rrs),
        }
        for (m, w), rrs in sorted(per_slice.items())
    ]
    return {
        "dataset": gold.version,
        "split": gold.split,
        "public_digest": gold.public_digest,
        "summary": summary,
        "no_evidence_queries": sum(not label.sufficient for label in labels.values()),
        "paired_hybrid_vs_bm25": _paired(query_scores),
        "queries": query_scores,
    }


def _paired(rows: list[dict]) -> dict:
    scores = defaultdict(dict)
    for row in rows:
        if row["wording"] == "paraphrase":
            scores[row["incident"]][row["method"]] = row["rr_at_5"]
    deltas = [s["hybrid"] - s["bm25"] for s in scores.values() if {"hybrid", "bm25"} <= s.keys()]
    if not deltas:
        return {}
    wins = Counter("wins" if x > 0 else "losses" if x < 0 else "ties" for x in deltas)
    rng = np.random.default_rng(2026)
    boot = rng.choice(deltas, size=(10_000, len(deltas)), replace=True).mean(axis=1)
    return {
        "unit": "base incident, paraphrase",
        "n": len(deltas),
        "mean_mrr_delta": mean(deltas),
        "bootstrap_95_percentile_interval": np.quantile(boot, [0.025, 0.975]).tolist(),
        **{key: wins[key] for key in ("wins", "losses", "ties")},
    }
