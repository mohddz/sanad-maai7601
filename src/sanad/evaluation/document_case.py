"""Prepare, rank, replay and score an authentic-text, AI-judged single-report case.

Inference consumes only PublicBundle. Frozen labels are checked as opaque bytes;
only the separate score command parses relevance judgments. No earlier experiment
or its endpoint is modified by this additive case-study workflow.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import re
import subprocess
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from sanad.evaluation.tie_audit import first_gold_bucket
from sanad.public import Case, Passage, PublicBundle, PublicModel, Query
from sanad.retrieval import (
    BGE,
    BGE_MODEL,
    BGE_PREFIX,
    BGE_REVISION,
    BGE_WEIGHTS_SHA256,
    BM25_B,
    BM25_K1,
    METHODS,
    REVIEW_BUDGET,
    RRF_K,
    TOKEN,
    Run,
    rank_bundle,
)

ROOT = Path(__file__).resolve().parents[3]
STATUS = "authentic-text AI-judged case study"
NAMESPACE = "sanad-document-case-v1|"
DOCUMENT_PREFIX = "Toddbrook Reservoir Independent Review Report.\n"
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
OPAQUE_ID = re.compile(r"[pq]_[0-9a-f]{20,64}\Z")
MODEL_FILES = frozenset(
    {
        "config.json",
        "model.safetensors",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
    }
)
BASE_PACKAGES = ("numpy", "pydantic")
MODEL_PACKAGES = (*BASE_PACKAGES, "torch", "transformers", "tokenizers", "safetensors")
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
CONTROLS = (
    "longest",
    "shortest",
    "longest_last",
    "causal_cues",
    "source_order",
    "opaque_id_order",
    "uniform_random",
)


class Paragraph(BaseModel):
    """Conversion metadata may grow; none is copied into the public bundle."""

    model_config = ConfigDict(extra="ignore")
    paragraph_id: str
    text: str = Field(min_length=1)
    pdf_pages: list[int] = Field(min_length=1)
    printed_pages: list[int] = Field(min_length=1)
    source_spans: list = Field(min_length=1)
    word_count: int = Field(ge=1)
    retrieval_token_count: int = Field(ge=1)


class Paragraphs(BaseModel):
    model_config = ConfigDict(extra="ignore")
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    paragraphs: list[Paragraph] = Field(min_length=REVIEW_BUDGET)


class AuthorQuestion(PublicModel):
    query_id: str
    text: str = Field(min_length=1)
    author_support_ids: list[str] = Field(min_length=1)
    length_stratum: Literal["short", "medium", "long"]
    rationale: str = Field(min_length=1)


class Questions(PublicModel):
    questions: list[AuthorQuestion] = Field(min_length=1)


class ReviewQuestion(PublicModel):
    query_id: str
    text: str


class ReviewPacket(PublicModel):
    public_sha256: str
    passages: list[Passage]
    questions: list[ReviewQuestion]


class QueryLabel(PublicModel):
    query_id: str
    status: Literal["answerable", "no_support", "excluded"]
    sufficient_ids: list[str]
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_support(self) -> QueryLabel:
        if len(set(self.sufficient_ids)) != len(self.sufficient_ids):
            raise ValueError("Duplicate sufficient IDs")
        if bool(self.sufficient_ids) != (self.status == "answerable"):
            raise ValueError("Only answerable queries must have nonempty sufficient IDs")
        return self


class Labels(PublicModel):
    public_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    queries: list[QueryLabel] = Field(min_length=1)


def _json_bytes(value: dict | list) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _unique(items, attr: str, description: str) -> dict:
    result = {}
    for item in items:
        key = getattr(item, attr)
        if key in result:
            raise ValueError(f"Duplicate {description}: {key}")
        result[key] = item
    return result


def _public_shape(public: PublicBundle) -> None:
    if len(public.cases) != 1 or len(public.cases[0].passages) < REVIEW_BUDGET:
        raise ValueError("A document case requires one complete corpus with at least five passages")
    for prefix, ids in (
        ("p_", [p.passage_id for p in public.cases[0].passages]),
        ("q_", [q.query_id for q in public.queries]),
    ):
        if any(not value.startswith(prefix) or not OPAQUE_ID.fullmatch(value) for value in ids):
            raise ValueError("Expected opaque passage and query IDs")


def prepare(paragraphs_path: Path, questions_path: Path, out: Path) -> dict:
    """Export every paragraph in source order; author targets stay private."""
    if out.exists():
        raise ValueError(
            "Choose a new preparation directory; existing output cannot be overwritten"
        )
    paragraphs = Paragraphs.model_validate_json(paragraphs_path.read_bytes())
    questions = Questions.model_validate_json(questions_path.read_bytes())
    by_id = _unique(paragraphs.paragraphs, "paragraph_id", "source paragraph")
    _unique(questions.questions, "query_id", "author question")
    for item in paragraphs.paragraphs:
        if item.word_count != len(item.text.split()):
            raise ValueError("Paragraph word_count does not match visible text")
        if item.retrieval_token_count != len(TOKEN.findall(item.text)):
            raise ValueError("Paragraph retrieval_token_count does not match visible text")
    for item in questions.questions:
        if len(set(item.author_support_ids)) != len(item.author_support_ids):
            raise ValueError("Duplicate author support IDs")
        if not set(item.author_support_ids) <= by_id.keys():
            raise ValueError("Author support outside complete corpus")
    case_id = "c_" + sha256((NAMESPACE + paragraphs.source_sha256).encode()).hexdigest()[:20]
    public = PublicBundle(
        cases=[
            Case(
                case_id=case_id,
                passages=[
                    Passage(passage_id=p.paragraph_id, text=DOCUMENT_PREFIX + p.text)
                    for p in by_id.values()
                ],
            )
        ],
        queries=[
            Query(query_id=q.query_id, case_id=case_id, text=q.text) for q in questions.questions
        ],
    )
    _public_shape(public)
    payload = _json_bytes(public.model_dump())
    public_sha = sha256(payload).hexdigest()
    packet = ReviewPacket(
        public_sha256=public_sha,
        passages=public.cases[0].passages,
        questions=[ReviewQuestion(query_id=q.query_id, text=q.text) for q in public.queries],
    )
    collection = {
        "status": STATUS,
        "source_sha256": paragraphs.source_sha256,
        "paragraphs_sha256": digest(paragraphs_path),
        "questions_sha256": digest(questions_path),
        "public_sha256": public_sha,
        "public_digest": public.digest(),
        "case_id": case_id,
        "counts": {"events": 1, "passages": len(by_id), "queries": len(public.queries)},
        "all_queries_search_complete_corpus": True,
        "case_id_derivation": "c_ + sha256(namespace + source_sha256)[:20]",
        "namespace": NAMESPACE,
        "public_passage_prefix": DOCUMENT_PREFIX,
        "prefix_scope": (
            "Uniform published document title supplies document identity only; it does not "
            "supply a missing decision/reason or another paragraph's premise."
        ),
        "token_regex": TOKEN.pattern,
        "passages": [p.model_dump() for p in paragraphs.paragraphs],
        "author_questions": [q.model_dump() for q in questions.questions],
    }
    out.mkdir(parents=True)
    (out / "public.json").write_bytes(payload)
    (out / "review-packet.json").write_bytes(_json_bytes(packet.model_dump()))
    (out / "collection.json").write_bytes(_json_bytes(collection))
    return collection


def fixed_settings() -> dict:
    """The existing experiment settings, checked before constructing an encoder."""
    return {
        "review_budget": REVIEW_BUDGET,
        "tie_breaker": "passage_id ascending",
        "bm25": {"k1": BM25_K1, "b": BM25_B},
        "bge": {"model": BGE_MODEL, "revision": BGE_REVISION, "query_prefix": BGE_PREFIX},
        "rrf_constant": RRF_K,
    }


def _repository_path(relative: str) -> Path:
    path = (ROOT / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(ROOT):
        raise ValueError("Frozen path outside repository")
    return path


def validate_freeze(freeze_path: Path, public_path: Path) -> dict:
    """Verify all frozen bytes, including labels, without parsing their content."""
    freeze = json.loads(freeze_path.read_bytes())
    if freeze.get("status") != STATUS:
        raise ValueError("Unexpected freeze status")
    files = freeze.get("files", {})
    if not isinstance(files, dict):
        raise ValueError("Freeze files must map repository paths to SHA256 hashes")
    labels_path = freeze.get("scoring_labels")
    if not isinstance(labels_path, str):
        raise ValueError("Freeze must identify scoring_labels as a repository-relative path")
    required = {
        "src/sanad/public.py",
        "src/sanad/retrieval.py",
        "src/sanad/evaluation/document_case.py",
        "src/sanad/evaluation/tie_audit.py",
        "uv.lock",
        labels_path,
    }
    if not required <= files.keys():
        raise ValueError("Freeze lacks required code/environment/scoring-label files")
    for relative, expected in files.items():
        if (
            not isinstance(relative, str)
            or not isinstance(expected, str)
            or not SHA256.fullmatch(expected)
        ):
            raise ValueError("Invalid frozen path or SHA256")
        if digest(_repository_path(relative)) != expected:
            raise ValueError(f"Changed frozen file: {relative}")
    try:
        public_relative = str(public_path.resolve().relative_to(ROOT))
    except ValueError as exc:
        raise ValueError("Public packet must be inside repository") from exc
    if public_relative not in files:
        raise ValueError("Public packet is not frozen")
    if labels_path == public_relative:
        raise ValueError("Scoring labels and public packet must be separate files")
    if freeze.get("settings") != fixed_settings():
        raise ValueError("Runtime settings differ from published freeze")
    snapshot = freeze.get("model_snapshot", {})
    model_files = snapshot.get("files", {})
    if set(model_files) != MODEL_FILES or any(
        not isinstance(value, str) or not SHA256.fullmatch(value) for value in model_files.values()
    ):
        raise ValueError("Freeze must pin all six model/tokenizer files")
    if model_files["model.safetensors"] != BGE_WEIGHTS_SHA256:
        raise ValueError("Frozen BGE weights differ from original pinned revision")
    dependencies = freeze.get("dependencies", {})
    if not isinstance(dependencies, dict) or any(
        not isinstance(dependencies.get(package), str) or not dependencies[package]
        for package in MODEL_PACKAGES
    ):
        raise ValueError("Freeze must pin all runtime dependency versions")
    if not isinstance(freeze.get("public_digest"), str) or not SHA256.fullmatch(
        freeze["public_digest"]
    ):
        raise ValueError("Freeze lacks public_digest")
    return freeze


def _embedding_texts(public: PublicBundle) -> list[str]:
    texts = list(dict.fromkeys(p.text for c in public.cases for p in c.passages))
    return texts + [BGE_PREFIX + q.text for q in public.queries]


def _validate_vectors(texts: list[str], vectors: np.ndarray) -> None:
    if (
        vectors.ndim != 2
        or vectors.shape[0] != len(texts)
        or vectors.shape[1] < 1
        or not np.issubdtype(vectors.dtype, np.floating)
        or not np.isfinite(vectors).all()
    ):
        raise ValueError(
            "Recorded embeddings must be a finite floating matrix with one row per text"
        )


def run(
    public_path: Path,
    freeze_path: Path,
    out: Path,
    model_dir: Path | None = None,
    replay: Path | None = None,
) -> dict:
    """Rank the public bundle with a local pinned encoder or captured NumPy vectors."""
    if (model_dir is None) == (replay is None):
        raise ValueError("Specify exactly one local model directory or recorded-vector replay")
    if out.exists():
        raise ValueError("Choose a new output directory; existing runs cannot be overwritten")
    started, clock = datetime.now(UTC).isoformat(), perf_counter()
    freeze = validate_freeze(freeze_path, public_path)
    public = PublicBundle.model_validate_json(public_path.read_bytes())
    _public_shape(public)
    if public.digest() != freeze["public_digest"]:
        raise ValueError("Frozen public_digest mismatch")
    packages = BASE_PACKAGES if replay is not None else MODEL_PACKAGES
    dependencies = {package: version(package) for package in packages}
    for package, actual in dependencies.items():
        if actual != freeze["dependencies"][package]:
            raise ValueError(f"Runtime dependency differs from freeze: {package}")
    texts = _embedding_texts(public)
    truncation = None
    original_provenance_sha = None
    if replay is not None:
        provenance_path = replay / "run-provenance.json"
        original = json.loads(provenance_path.read_bytes())
        if (
            original.get("public_digest") != public.digest()
            or original.get("public_sha256") != digest(public_path)
            or original.get("freeze_sha256") != digest(freeze_path)
            or original.get("settings") != fixed_settings()
        ):
            raise ValueError("Recorded-vector replay identity mismatch")
        for name, key in (
            ("embedding-texts.json", "embedding_texts_sha256"),
            ("embeddings.npz", "embeddings_sha256"),
        ):
            if original.get(key) != digest(replay / name):
                raise ValueError(f"Changed recorded replay file: {name}")
        if json.loads((replay / "embedding-texts.json").read_bytes()) != texts:
            raise ValueError("Recorded embedding texts/order differ from public inputs")
        with np.load(replay / "embeddings.npz", allow_pickle=False) as stored:
            if set(stored.files) != {"vectors"}:
                raise ValueError("Recorded archive must contain exactly vectors")
            vectors = stored["vectors"]
        original_provenance_sha = digest(provenance_path)
        truncation = original.get("input_truncation")
    else:
        for relative, expected in freeze["model_snapshot"]["files"].items():
            if digest(model_dir / relative) != expected:
                raise ValueError(f"Pinned model/tokenizer file mismatch: {relative}")
        model = BGE(model_dir)
        tokenized = model.tokenizer(texts, truncation=False, add_special_tokens=True)["input_ids"]
        lengths = [len(tokens) for tokens in tokenized]
        truncation = {
            "max_length": 512,
            "token_lengths_with_special_tokens": lengths,
            "truncated_input_indexes": [i for i, length in enumerate(lengths) if length > 512],
            "n_truncated_inputs": sum(length > 512 for length in lengths),
        }
        vectors = model.encode(texts)
    _validate_vectors(texts, vectors)

    def encode(requested: list[str]) -> np.ndarray:
        if requested != texts:
            raise ValueError("Ranker embedding request differs from captured public texts")
        return vectors

    rankings = rank_bundle(public, METHODS, encode)
    if rankings.settings != freeze["settings"]:
        raise ValueError("Runtime settings differ from published freeze")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    out.mkdir(parents=True)
    (out / "rankings.json").write_text(rankings.model_dump_json(indent=2) + "\n")
    (out / "embedding-texts.json").write_bytes(_json_bytes(texts))
    np.savez_compressed(out / "embeddings.npz", vectors=vectors)
    provenance = {
        "status": STATUS,
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": perf_counter() - clock,
        "mode": "recorded-vector replay"
        if replay is not None
        else "pinned local encoder inference",
        "commit": commit,
        "freeze_sha256": digest(freeze_path),
        "public_sha256": digest(public_path),
        "public_digest": public.digest(),
        "settings": rankings.settings,
        "python": platform.python_version(),
        "dependencies": dependencies,
        "rankings_sha256": digest(out / "rankings.json"),
        "embedding_texts_sha256": digest(out / "embedding-texts.json"),
        "embeddings_sha256": digest(out / "embeddings.npz"),
        "input_truncation": truncation,
        "replay_source_provenance_sha256": original_provenance_sha,
        "labels_parsed_during_inference": False,
        "human_validation": False,
        "timing_limit": "Local execution timing; not independently timestamped or a speed study.",
    }
    (out / "run-provenance.json").write_bytes(_json_bytes(provenance))
    return provenance


def control_scores(passages: list[Passage]) -> dict[str, dict[str, float]]:
    """Query-blind controls fixed before retrieval; TOKEN lengths, not BGE tokens."""
    lengths = {p.passage_id: len(TOKEN.findall(p.text)) for p in passages}
    longest = max(lengths.values())
    opaque = {pid: i for i, pid in enumerate(sorted(lengths))}
    scores = {name: {} for name in CONTROLS}
    for i, passage in enumerate(passages):
        pid = passage.passage_id
        scores["longest"][pid] = lengths[pid]
        scores["shortest"][pid] = -lengths[pid]
        scores["longest_last"][pid] = -1 if lengths[pid] == longest else lengths[pid]
        scores["causal_cues"][pid] = sum(
            len(re.findall(r"(?<!\w)" + re.escape(cue) + r"(?!\w)", passage.text.casefold()))
            for cue in CAUSAL_CUES
        )
        scores["source_order"][pid] = -i
        scores["opaque_id_order"][pid] = -opaque[pid]
        scores["uniform_random"][pid] = 0.0
    return scores


def expected_tied(scores: dict[str, float], sufficient: set[str]) -> dict:
    """Exact first-support expectation across uniform permutations in each tie."""
    if not sufficient:
        return {"expected_mrr_at_5": 0.0, "expected_hit_at_5": 0.0}
    if not sufficient <= scores.keys() or not all(math.isfinite(s) for s in scores.values()):
        raise ValueError("Invalid score universe")
    first_score = max(scores[pid] for pid in sufficient)
    bucket = {pid for pid, value in scores.items() if value == first_score}
    offset = sum(value > first_score for value in scores.values())
    return first_gold_bucket(len(bucket), len(bucket & sufficient), offset)


def _metrics(order: list[str], sufficient: set[str]) -> dict:
    rank = next((i for i, pid in enumerate(order[:REVIEW_BUDGET], 1) if pid in sufficient), None)
    return {
        "first_sufficient_rank": rank,
        "mrr_at_5": 1 / rank if rank else 0.0,
        "hit_at_5": float(rank is not None),
        "top1_correct": order[0] in sufficient,
    }


def query_blind_upper_bound(labels: list[QueryLabel]) -> dict:
    """Gold-aware ceiling for one shared order when query supports are disjoint."""
    eligible = [label for label in labels if label.status == "answerable"]
    n = len(eligible)
    seen = set()
    overlap = False
    for label in eligible:
        supports = set(label.sufficient_ids)
        overlap |= bool(seen & supports)
        seen.update(supports)
    applicable = bool(n) and not overlap
    cutoff = min(REVIEW_BUDGET, n)
    return {
        "applicable": applicable,
        "reason": (
            "No eligible answerable queries."
            if not n
            else "Support sets overlap across eligible queries; the disjoint-set bound is invalid."
            if overlap
            else (
                "Eligible sufficient-ID sets are pairwise disjoint. A shared ranking's first "
                "supports occupy distinct ranks, at best 1 through min(5, n_queries); "
                "multiple supports within one query do not change this ceiling."
            )
        ),
        "n_queries": n,
        "mrr_at_5": sum(1 / rank for rank in range(1, cutoff + 1)) / n if applicable else None,
        "hit_at_5": cutoff / n if applicable else None,
        "scope": (
            "gold-aware bound over a single shared order, not runnable baseline/population claim"
        ),
    }


def score(public: PublicBundle, labels: Labels, rankings: Run, public_sha256: str) -> dict:
    """Join labels only here; score answerable questions over one shared corpus."""
    public = PublicBundle.model_validate(public.model_dump())
    labels = Labels.model_validate(labels.model_dump())
    _public_shape(public)
    if labels.public_sha256 != public_sha256:
        raise ValueError("Labels public SHA256 mismatch")
    if rankings.public_digest != public.digest():
        raise ValueError("Ranking public_digest mismatch")
    if rankings.settings != fixed_settings():
        raise ValueError("Ranking settings differ from fixed document-case settings")
    queries = {q.query_id: q for q in public.queries}
    judgments = _unique(labels.queries, "query_id", "label query")
    if judgments.keys() != queries.keys():
        raise ValueError("Labels must cover every public query exactly once")
    passages = public.cases[0].passages
    valid = {p.passage_id for p in passages}
    for label in judgments.values():
        if not set(label.sufficient_ids) <= valid:
            raise ValueError("Label sufficient ID outside public corpus")
    orders = {}
    for row in rankings.rankings:
        key = row.query_id, row.method
        if key in orders or row.query_id not in queries:
            raise ValueError("Duplicate ranking or unknown query")
        ids = [p.passage_id for p in row.passages]
        if len(ids) != REVIEW_BUDGET or len(set(ids)) != REVIEW_BUDGET:
            raise ValueError("Rankings require exactly five distinct passages")
        if not set(ids) <= valid or not all(math.isfinite(p.score) for p in row.passages):
            raise ValueError("Invalid ranked passage or nonfinite score")
        orders[key] = ids
    if orders.keys() != {(qid, method) for qid in queries for method in METHODS}:
        raise ValueError("Rankings must cover every query and original method exactly once")
    controls = control_scores(passages)
    rows = []
    for qid, label in judgments.items():
        if label.status != "answerable":
            continue
        sufficient = set(label.sufficient_ids)
        for method in (*METHODS, *CONTROLS):
            order = (
                orders[qid, method]
                if method in METHODS
                else sorted(controls[method], key=lambda pid: (-controls[method][pid], pid))
            )
            row = {
                "query_id": qid,
                "method": method,
                "sufficient_ids": sorted(sufficient),
                "ranked_ids": order[:REVIEW_BUDGET],
                **_metrics(order, sufficient),
            }
            if method in CONTROLS:
                row.update(expected_tied(controls[method], sufficient))
            rows.append(row)
    summary, examples = [], []
    for method in (*METHODS, *CONTROLS):
        group = [r for r in rows if r["method"] == method]
        control = method in CONTROLS
        summary.append(
            {
                "method": method,
                "n": len(group),
                "reference": "exact uniform within-score-tie expectation"
                if control
                else "frozen retrieval ranking",
                "mrr_at_5": mean(r["expected_mrr_at_5" if control else "mrr_at_5"] for r in group)
                if group
                else None,
                "hit_at_5": mean(r["expected_hit_at_5" if control else "hit_at_5"] for r in group)
                if group
                else None,
                "deterministic_mrr_at_5": mean(r["mrr_at_5"] for r in group) if group else None,
                "deterministic_hit_at_5": mean(r["hit_at_5"] for r in group) if group else None,
            }
        )
        if method in METHODS:
            failures = sorted(
                (r for r in group if not r["top1_correct"]), key=lambda r: r["query_id"]
            )
            if failures:
                first = failures[0]
                examples.append(
                    {
                        **first,
                        "question": queries[first["query_id"]].text,
                        "top1_passage": next(
                            p.model_dump()
                            for p in passages
                            if p.passage_id == first["ranked_ids"][0]
                        ),
                        "sufficient_passages": [
                            p.model_dump()
                            for p in passages
                            if p.passage_id in first["sufficient_ids"]
                        ],
                        "selection": "smallest query ID with a top-1 method failure",
                    }
                )
    indexed = {(r["query_id"], r["method"]): r for r in rows}
    paired = []
    for baseline in ("bm25", "bge"):
        deltas = [
            r["mrr_at_5"] - indexed[r["query_id"], baseline]["mrr_at_5"]
            for r in rows
            if r["method"] == "hybrid"
        ]
        paired.append(
            {
                "contrast": "hybrid-" + baseline,
                "display_contrast": "RRF-" + ("BM25" if baseline == "bm25" else "BGE"),
                "n": len(deltas),
                "wins": sum(delta > 0 for delta in deltas),
                "losses": sum(delta < 0 for delta in deltas),
                "ties": sum(delta == 0 for delta in deltas),
                "mean_mrr_delta": mean(deltas) if deltas else None,
                "interpretation": "descriptive within-case paired query differences",
            }
        )
    status_counts = Counter(label.status for label in judgments.values())
    return {
        "status": STATUS,
        "public_sha256": public_sha256,
        "public_digest": public.digest(),
        "method_names": {"hybrid": "equal-weight full-list RRF"},
        "counts": {
            "events": 1,
            "passages": len(passages),
            "queries": len(queries),
            "answerable": status_counts["answerable"],
            "no_support": status_counts["no_support"],
            "excluded": status_counts["excluded"],
            "sufficient_query_passage_pairs": sum(
                len(q.sufficient_ids) for q in judgments.values()
            ),
            "status": {
                name: status_counts[name] for name in ("answerable", "no_support", "excluded")
            },
        },
        "summary": summary,
        "paired_contrasts": paired,
        "query_blind_upper_bound": query_blind_upper_bound(list(judgments.values())),
        "queries": rows,
        "exclusions": [q.model_dump() for q in judgments.values() if q.status != "answerable"],
        "examples": examples,
        "controls": {
            "causal_cues": list(CAUSAL_CUES),
            "token_regex": TOKEN.pattern,
            "length": "retrieval TOKEN count; longest/shortest tied on equal lengths",
            "longest_last": (
                "All maximum-length passages last; remaining passages decreasing token length; "
                "exact uniform expectation within equal-length tiers."
            ),
            "ties": "Exact uniform within-score-tie MRR/Hit; opaque-ID ties diagnostic only.",
            "uniform_random": "All corpus passages in one tied bucket; exact expectation.",
            "source_order": "Original paragraph order; no ties.",
            "opaque_id_order": "Ascending opaque IDs; an order diagnostic, not random sampling.",
        },
        "inclusion": "Only answerable queries enter metric means; all label statuses counted.",
        "limitations": (
            "One human-authored investigation/event; AI-authored questions, AI-only relevance "
            "labels and adjudication, without human reliability validation. Correlated queries "
            "permit descriptive within-case results only: no event bootstrap confidence interval "
            "or broad real-world generalization. Source/model pretraining exposure is unknown; "
            "human source authorship does not validate judgments or measure reviewer time."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    for name in ("paragraphs", "questions", "out"):
        prep.add_argument("--" + name, type=Path, required=True)
    runner = commands.add_parser("run")
    for name in ("public", "freeze", "out"):
        runner.add_argument("--" + name, type=Path, required=True)
    mode = runner.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model-dir", type=Path)
    mode.add_argument("--replay", type=Path)
    scorer = commands.add_parser("score")
    for name in ("public", "labels", "rankings", "out"):
        scorer.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.paragraphs, args.questions, args.out)
    elif args.command == "run":
        print(
            json.dumps(
                run(args.public, args.freeze, args.out, args.model_dir, args.replay), indent=2
            )
        )
    else:
        if args.out.exists():
            raise ValueError("Existing score output cannot be overwritten")
        result = score(
            PublicBundle.model_validate_json(args.public.read_bytes()),
            Labels.model_validate_json(args.labels.read_bytes()),
            Run.model_validate_json(args.rankings.read_bytes()),
            digest(args.public),
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(_json_bytes(result))


if __name__ == "__main__":
    main()
