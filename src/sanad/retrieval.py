"""Within-incident retrieval over the public bundle."""

import re
from collections import Counter
from collections.abc import Callable
from functools import cache
from hashlib import file_digest
from math import log1p
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel

from sanad.public import Passage, PublicBundle

BGE_MODEL = "BAAI/bge-small-en-v1.5"
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
BGE_PREFIX = "Represent this sentence for searching relevant passages: "
BGE_WEIGHTS_SHA256 = "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad"
REVIEW_BUDGET = 5
BM25_K1 = 1.2
BM25_B = 0.75
RRF_K = 60
Method = Literal["bm25", "bge", "hybrid"]
METHODS: tuple[Method, ...] = ("bm25", "bge", "hybrid")
TOKEN = re.compile(r"\w+(?:-\w+)*")


class RankedPassage(BaseModel):
    passage_id: str
    score: float


class Ranking(BaseModel):
    query_id: str
    method: Method
    passages: list[RankedPassage]


class Run(BaseModel):
    public_digest: str
    settings: dict
    rankings: list[Ranking]


class BM25:
    def __init__(self, passages: list[Passage]) -> None:
        self.counts = [Counter(TOKEN.findall(p.text.casefold())) for p in passages]
        df = Counter(term for counts in self.counts for term in counts)
        n = len(passages)
        self.idf = {term: log1p((n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}
        lengths = [sum(counts.values()) for counts in self.counts]
        avg_length = sum(lengths) / n or 1
        self.norm = [BM25_K1 * (1 - BM25_B + BM25_B * length / avg_length) for length in lengths]

    def score(self, query: str) -> list[float]:
        terms = sorted(set(TOKEN.findall(query.casefold())) & self.idf.keys())
        return [
            sum(self.idf[t] * tf * (BM25_K1 + 1) / (tf + norm) for t in terms if (tf := counts[t]))
            for counts, norm in zip(self.counts, self.norm, strict=True)
        ]


class BGE:
    def __init__(self, model_dir: Path | None = None) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        if model_dir is not None:
            with (model_dir / "model.safetensors").open("rb") as weights:
                if file_digest(weights, "sha256").hexdigest() != BGE_WEIGHTS_SHA256:
                    raise ValueError("Local BGE weights do not match the pinned revision")
        source = str(model_dir) if model_dir is not None else BGE_MODEL
        options = (
            {"local_files_only": True} if model_dir is not None else {"revision": BGE_REVISION}
        )
        self.tokenizer = AutoTokenizer.from_pretrained(source, **options)
        self.model = AutoModel.from_pretrained(source, use_safetensors=True, **options).eval()
        self.torch = torch
        torch.set_num_threads(4)

    def encode(self, texts: list[str]) -> np.ndarray:
        batches = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), 32):
                tokens = self.tokenizer(
                    texts[start : start + 32],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                cls = self.model(**tokens).last_hidden_state[:, 0, :]
                batches.append(self.torch.nn.functional.normalize(cls, dim=1).cpu().numpy())
        return np.concatenate(batches)


def _order(passages: list[Passage], scores: list[float]) -> list[int]:
    return sorted(range(len(passages)), key=lambda i: (-scores[i], passages[i].passage_id))


def reciprocal_rank_fusion(lexical: list[int], semantic: list[int]) -> list[float]:
    scores = [0.0] * len(lexical)
    for order in (lexical, semantic):
        for rank, i in enumerate(order, 1):
            scores[i] += 1 / (RRF_K + rank)
    return scores


def rank_bundle(
    bundle: PublicBundle,
    methods: tuple[Method, ...] = METHODS,
    encode: Callable[[list[str]], np.ndarray] | None = None,
) -> Run:
    cases = {case.case_id: case.passages for case in bundle.cases}

    @cache
    def lexical_index(case_id: str) -> BM25:
        return BM25(cases[case_id])

    dense = any(method in ("bge", "hybrid") for method in methods)
    vectors = {}
    if dense:
        if encode is None:
            raise ValueError("An encoder is required for BGE and hybrid retrieval")
        texts = list(dict.fromkeys(p.text for case in bundle.cases for p in case.passages))
        texts.extend(BGE_PREFIX + query.text for query in bundle.queries)
        vectors = dict(zip(texts, encode(texts), strict=True))

    rankings = []
    for query in bundle.queries:
        passages = cases[query.case_id]
        scores: dict[Method, list[float]] = {}
        if "bm25" in methods or "hybrid" in methods:
            scores["bm25"] = lexical_index(query.case_id).score(query.text)
        if dense:
            matrix = np.stack([vectors[p.text] for p in passages])
            scores["bge"] = (matrix @ vectors[BGE_PREFIX + query.text]).tolist()
        if "hybrid" in methods:
            scores["hybrid"] = reciprocal_rank_fusion(
                _order(passages, scores["bm25"]), _order(passages, scores["bge"])
            )
        for method in methods:
            order = _order(passages, scores[method])[:REVIEW_BUDGET]
            rankings.append(
                Ranking(
                    query_id=query.query_id,
                    method=method,
                    passages=[
                        RankedPassage(passage_id=passages[i].passage_id, score=scores[method][i])
                        for i in order
                    ],
                )
            )
    return Run(
        public_digest=bundle.digest(),
        settings={
            "review_budget": REVIEW_BUDGET,
            "tie_breaker": "passage_id ascending",
            "bm25": {"k1": BM25_K1, "b": BM25_B},
            "bge": {"model": BGE_MODEL, "revision": BGE_REVISION, "query_prefix": BGE_PREFIX}
            if dense
            else None,
            "rrf_constant": RRF_K if "hybrid" in methods else None,
        },
        rankings=rankings,
    )
