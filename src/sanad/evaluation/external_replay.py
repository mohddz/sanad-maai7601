"""Recompute all external rankings offline from saved, verified embeddings."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from sanad.public import PublicBundle
from sanad.retrieval import rank_bundle


def replay(public: PublicBundle, run_dir: Path):
    provenance = json.loads((run_dir / "run-provenance.json").read_text())
    path = run_dir / "embeddings.npz"
    if provenance["public_digest"] != public.digest():
        raise ValueError("Embedding run refers to another public corpus")
    if sha256(path.read_bytes()).hexdigest() != provenance["embedding_sha256"]:
        raise ValueError("Embedding archive changed")
    with np.load(path, allow_pickle=False) as archive:
        vectors = archive["vectors"]
    expected = (run_dir / "embedding-input-digest.txt").read_text().strip()

    def encode(texts):
        actual = sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
        if actual != expected:
            raise ValueError("Embedding input text or its order changed")
        if vectors.ndim != 2 or len(vectors) != len(texts) or not np.isfinite(vectors).all():
            raise ValueError("Invalid stored embedding matrix")
        return vectors

    return rank_bundle(public, encode=encode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Refusing to overwrite a replay")
    public = PublicBundle.model_validate_json(args.public.read_text())
    run = replay(public, args.run_dir)
    with args.out.open("x") as handle:
        handle.write(run.model_dump_json(indent=2) + "\n")


if __name__ == "__main__":
    main()
