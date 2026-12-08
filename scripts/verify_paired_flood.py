"""Check recorded rebuild/replay and independently join raw ranks to judgments."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuilt", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument(
        "--model-dir", type=Path, required=True, help="Cached tokenizer, no model load"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = Path("data/paired-flood")
    results = Path("results/paired-flood")
    frozen = json.loads((source / "freeze.json").read_text())["files"]
    if any(digest(Path(path)) != expected for path, expected in frozen.items()):
        raise ValueError("A frozen file has changed")
    rebuilt = {
        n: digest(source / n) == digest(args.rebuilt / n)
        for n in [
            "public-dev.json",
            "public-test.json",
            "review-dev.json",
            "review-test.json",
            "collection.json",
            "author-key.json",
        ]
    }
    replay = {
        "metrics.json": digest(results / "metrics.json") == digest(args.replay / "metrics.json"),
        "rankings.json": digest(results / "raw/rankings.json")
        == digest(args.replay / "rankings.json"),
    }
    if not all(rebuilt.values()) or not all(replay.values()):
        raise ValueError("Rebuild or replay differs")
    adjudication = json.loads((source / "adjudication-test.json").read_text())
    gold = {
        d[k]: set(d["sufficient_ids"])
        for d in adjudication["decisions"]
        if d["status"] == "answerable"
        for k in ["ordinary_query_id", "operational_query_id"]
    }
    runs = json.loads((results / "raw/rankings.json").read_text())["rankings"]
    scores = {}
    for row in runs:
        if row["query_id"] not in gold:
            continue
        rank = next(
            (
                i
                for i, p in enumerate(row["passages"], 1)
                if p["passage_id"] in gold[row["query_id"]]
            ),
            None,
        )
        scores[row["query_id"], row["method"]] = (1 / rank if rank else 0, int(rank is not None))
    summary = json.loads((results / "metrics.json").read_text())["summary"]
    independent = {}
    for style in ["ordinary", "operational"]:
        ids = [
            d[style + "_query_id"] for d in adjudication["decisions"] if d["status"] == "answerable"
        ]
        for method in ["bm25", "bge", "hybrid"]:
            values = np.array([scores[qid, method] for qid in ids]).mean(axis=0)
            expected = next(x for x in summary if x["wording"] == style and x["method"] == method)
            if not np.allclose(
                values, [expected["mrr_at_5"], expected["hit_at_5"]], atol=1e-14, rtol=0
            ):
                raise ValueError("Independent first-hit join differs")
            independent[style + "/" + method] = {
                "mrr_at_5": float(values[0]),
                "hit_at_5": float(values[1]),
            }
    from transformers import AutoTokenizer

    texts = json.loads((results / "raw/embedding-texts.json").read_text())
    vectors = np.load(results / "raw/embeddings.npz", allow_pickle=False)["vectors"]
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    lengths = [len(x) for x in tokenizer(texts, truncation=False)["input_ids"]]
    args.out.write_text(
        json.dumps(
            {
                "conversion_byte_identical": rebuilt,
                "replay_byte_identical": replay,
                "independent_first_hit_join": independent,
                "embedding_shape": list(vectors.shape),
                "max_norm_error": float(np.max(np.abs(np.linalg.norm(vectors, axis=1) - 1))),
                "input_text_count": len(texts),
                "max_input_tokens": max(lengths),
                "inputs_over_512": sum(n > 512 for n in lengths),
                "method": (
                    "Source-to-public rebuild, saved-vector rank replay, scorer replay and "
                    "separate raw-ID first-hit join; no second encoder run."
                ),
                "freeze_entries_verified": len(
                    json.loads((source / "freeze.json").read_text())["files"]
                ),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
