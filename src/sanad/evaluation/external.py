"""Prepare and score external SciFact evidence retrieval without changing rankers.

All original development claims enter inference. Only claims with annotated
SUPPORT/CONTRADICT evidence enter retrieval metrics; cited-but-unjudged abstracts
are never promoted to evidence. No new labels or answerability decisions are made.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean

import numpy as np

from sanad.evaluation.diagnostics import expected_random
from sanad.public import Case, Passage, PublicBundle, Query
from sanad.retrieval import METHODS, REVIEW_BUDGET, TOKEN, Run

CASE_ID = "scifact"
BOOTSTRAP_SEED = 7601
BOOTSTRAP_RESAMPLES = 10_000
CONTROLS = ("descending_token_length", "ascending_document_id", "uniform_random_expected")


def _identifier(value: object, kind: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{kind} must be a nonempty string or integer")
    result = str(value)
    if not result or result.strip() != result:
        raise ValueError(f"{kind} must be a nonempty string or integer")
    return result


def _text(value: object, kind: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{kind} must be nonempty text")
    return value


def prepare_scifact(corpus_rows: list[dict], claim_rows: list[dict]) -> tuple[PublicBundle, dict]:
    """Convert source text and evidence keys, preserving all documents and claims.

    ``cited_doc_ids`` identifies sources of a claim, not necessarily evidence.
    Its values deliberately have no effect on this conversion's qrels.
    """
    passages = []
    sentence_counts = {}
    for document in corpus_rows:
        doc_id = _identifier(document["doc_id"], "Document ID")
        if doc_id in sentence_counts:
            raise ValueError("Duplicate document ID")
        title = _text(document["title"], "Document title")
        abstract = document["abstract"]
        if not isinstance(abstract, list) or not abstract:
            raise ValueError("Abstract must be a nonempty list of sentences")
        sentences = [_text(sentence, "Abstract sentence") for sentence in abstract]
        sentence_counts[doc_id] = len(sentences)
        passages.append(Passage(passage_id=doc_id, text=" ".join([title, *sentences])))

    queries = []
    qrels = {}
    rationale_labels = Counter()
    for claim in claim_rows:
        query_id = _identifier(claim["id"], "Claim ID")
        if query_id in qrels:
            raise ValueError("Duplicate claim ID")
        query = Query(query_id=query_id, case_id=CASE_ID, text=_text(claim["claim"], "Claim"))
        evidence = claim["evidence"]
        if not isinstance(evidence, dict):
            raise ValueError("Evidence must be an object")
        relevant = []
        for raw_doc_id, rationales in evidence.items():
            doc_id = _identifier(raw_doc_id, "Evidence document ID")
            if doc_id not in sentence_counts:
                raise ValueError("Evidence document is absent from the corpus")
            if doc_id in relevant:
                raise ValueError("Duplicate normalized evidence document ID")
            if not isinstance(rationales, list) or not rationales:
                raise ValueError("Evidence must have at least one rationale")
            for rationale in rationales:
                if not isinstance(rationale, dict) or rationale.get("label") not in {
                    "SUPPORT",
                    "CONTRADICT",
                }:
                    raise ValueError("Rationale label must be SUPPORT or CONTRADICT")
                indices = rationale.get("sentences")
                if not isinstance(indices, list) or not indices:
                    raise ValueError("Rationale must name at least one sentence")
                if any(
                    type(index) is not int or not 0 <= index < sentence_counts[doc_id]
                    for index in indices
                ) or len(set(indices)) != len(indices):
                    raise ValueError("Rationale sentence indices must be distinct and in range")
                rationale_labels[rationale["label"]] += 1
            relevant.append(doc_id)
        queries.append(query)
        qrels[query_id] = sorted(relevant)

    public = PublicBundle(cases=[Case(case_id=CASE_ID, passages=passages)], queries=queries)
    excluded = sorted(query_id for query_id, relevant in qrels.items() if not relevant)
    labels = {
        "dataset": "SciFact original development split",
        "relevance_definition": "Source evidence keys with SUPPORT or CONTRADICT rationales",
        "public_digest": public.digest(),
        "qrels": qrels,
        "excluded_no_evidence": excluded,
        "source_counts": {
            "documents": len(passages),
            "claims": len(queries),
            "claims_with_evidence": len(queries) - len(excluded),
            "claims_without_annotated_evidence": len(excluded),
            "relevant_claim_document_pairs": sum(len(relevant) for relevant in qrels.values()),
            "rationales_by_label": dict(sorted(rationale_labels.items())),
        },
    }
    return public, labels


def _validated_qrels(public: PublicBundle, labels: dict) -> dict[str, set[str]]:
    if labels.get("public_digest") != public.digest():
        raise ValueError("Labels and public data have different digests")
    if len(public.cases) != 1:
        raise ValueError("External evaluation must rank one complete corpus")
    qrels = labels.get("qrels")
    if not isinstance(qrels, dict) or set(qrels) != {q.query_id for q in public.queries}:
        raise ValueError("Qrels must cover every public claim exactly once")
    documents = {passage.passage_id for passage in public.cases[0].passages}
    for relevant in qrels.values():
        if (
            not isinstance(relevant, list)
            or any(not isinstance(doc_id, str) for doc_id in relevant)
            or len(relevant) != len(set(relevant))
            or not set(relevant) <= documents
        ):
            raise ValueError("Qrels must contain distinct corpus document IDs")
    excluded = sorted(query_id for query_id, relevant in qrels.items() if not relevant)
    if labels.get("excluded_no_evidence") != excluded:
        raise ValueError("No-evidence exclusions disagree with the qrels")
    if len(excluded) == len(qrels):
        raise ValueError("No claims have annotated evidence")
    return {query_id: set(relevant) for query_id, relevant in qrels.items()}


def _paired(values: dict[str, dict[str, float]], method: str) -> dict:
    differences = np.asarray(
        [scores[method] - scores["bm25"] for scores in values.values()], dtype=float
    )
    bootstrap = np.random.default_rng(BOOTSTRAP_SEED).choice(
        differences, size=(BOOTSTRAP_RESAMPLES, len(differences)), replace=True
    )
    return {
        "comparison": f"{method} minus bm25",
        "unit": "Evidence-positive claim, conditional on this corpus and source judgments",
        "n": len(differences),
        "mean_mrr_delta": float(differences.mean()),
        "bootstrap_95_percentile_interval": np.quantile(
            bootstrap.mean(axis=1), [0.025, 0.975]
        ).tolist(),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "wins": int((differences > 0).sum()),
        "losses": int((differences < 0).sum()),
        "ties": int((differences == 0).sum()),
        "limitation": "Query resampling does not model related claims or incomplete annotation",
    }


def score_external(run: Run, public: PublicBundle, labels: dict) -> dict:
    """Score saved citations against external judgments, with query-blind controls."""
    relevant = _validated_qrels(public, labels)
    if run.public_digest != public.digest():
        raise ValueError("Rankings and public data have different digests")
    passages = public.cases[0].passages
    documents = {passage.passage_id for passage in passages}
    query_ids = [query.query_id for query in public.queries]
    predictions = {}
    for row in run.rankings:
        key = (row.query_id, row.method)
        if row.query_id not in relevant or key in predictions:
            raise ValueError("Ranking query is unknown or duplicated for its method")
        ids = [passage.passage_id for passage in row.passages]
        if (
            len(ids) != min(REVIEW_BUDGET, len(documents))
            or len(set(ids)) != len(ids)
            or not set(ids) <= documents
            or any(not isfinite(passage.score) for passage in row.passages)
        ):
            raise ValueError("Ranking must contain the distinct top-five corpus documents")
        predictions[key] = ids
    if set(predictions) != {(query_id, method) for query_id in query_ids for method in METHODS}:
        raise ValueError("All three methods must rank every public claim")

    lengths = {
        passage.passage_id: len(TOKEN.findall(passage.text.casefold())) for passage in passages
    }
    control_orders = {
        "descending_token_length": sorted(documents, key=lambda doc_id: (-lengths[doc_id], doc_id))[
            :REVIEW_BUDGET
        ],
        "ascending_document_id": sorted(documents)[:REVIEW_BUDGET],
    }
    rows = []
    values = {}
    for query_id in query_ids:
        eligible = bool(relevant[query_id])
        if eligible:
            values[query_id] = {}
        for method in (*METHODS, *CONTROLS):
            first = None
            rr = hit = None
            if eligible:
                if method == "uniform_random_expected":
                    expectation = expected_random(len(documents), len(relevant[query_id]))
                    rr, hit = expectation["mrr_at_5"], expectation["hit_at_5"]
                else:
                    order = (
                        control_orders[method]
                        if method in control_orders
                        else predictions[query_id, method]
                    )
                    first = next(
                        (
                            rank
                            for rank, doc_id in enumerate(order, 1)
                            if doc_id in relevant[query_id]
                        ),
                        None,
                    )
                    rr = 1 / first if first is not None else 0.0
                    hit = float(first is not None)
                values[query_id][method] = rr
            rows.append(
                {
                    "query_id": query_id,
                    "method": method,
                    "eligible": eligible,
                    "annotated_relevant_documents": len(relevant[query_id]),
                    "first_relevant_rank": first,
                    "rr_at_5": rr,
                    "hit_at_5": hit,
                }
            )

    return {
        "dataset": labels.get("dataset", "SciFact original development split"),
        "evaluation": "External document evidence retrieval; not a flood-domain test",
        "public_digest": public.digest(),
        "review_budget": REVIEW_BUDGET,
        "documents": len(documents),
        "inference_claims": len(query_ids),
        "scored_claims": len(values),
        "excluded_no_evidence": sorted(
            query_id for query_id in query_ids if not relevant[query_id]
        ),
        "exclusion_note": "No annotated evidence: retained in inference; no abstention test",
        "summary": [
            {
                "method": method,
                "n": len(values),
                "mrr_at_5": mean(row[method] for row in values.values()),
                "hit_at_5": mean(
                    row["hit_at_5"] for row in rows if row["method"] == method and row["eligible"]
                ),
            }
            for method in (*METHODS, *CONTROLS)
        ],
        "paired": [_paired(values, method) for method in ("hybrid", "bge")],
        "queries": rows,
    }


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _write_new(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--corpus", type=Path, required=True)
    prepare.add_argument("--claims", type=Path, required=True)
    prepare.add_argument("--out", type=Path, required=True)
    score = commands.add_parser("score")
    score.add_argument("--public", type=Path, required=True)
    score.add_argument("--labels", type=Path, required=True)
    score.add_argument("--rankings", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        public, labels = prepare_scifact(_read_jsonl(args.corpus), _read_jsonl(args.claims))
        args.out.mkdir(parents=True, exist_ok=False)
        _write_new(args.out / "public.json", public.model_dump())
        _write_new(args.out / "labels.json", labels)
        _write_new(args.out / "counts.json", labels["source_counts"])
    else:
        public = PublicBundle.model_validate_json(args.public.read_text(encoding="utf-8"))
        labels = json.loads(args.labels.read_text(encoding="utf-8"))
        run = Run.model_validate_json(args.rankings.read_text(encoding="utf-8"))
        _write_new(args.out, score_external(run, public, labels))


if __name__ == "__main__":
    main()
