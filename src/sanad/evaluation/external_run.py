"""Run the frozen external validation, retaining embeddings for offline replay."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np

from sanad.public import PublicBundle
from sanad.retrieval import BGE, rank_bundle


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def verify_freeze(root: Path, freeze_path: Path, model_dir: Path, commit: str) -> dict:
    """Check every frozen input and the complete local tokenizer/model snapshot."""
    freeze = json.loads(freeze_path.read_text())
    if freeze.get("status") != "external original-SciFact-dev; no tuning":
        raise ValueError("Unexpected external freeze status")
    if not freeze.get("files") or not freeze.get("model_files"):
        raise ValueError("Freeze must include data, code and model files")
    for filename, expected in freeze["files"].items():
        if digest(root / filename) != expected:
            raise ValueError(f"Frozen input changed: {filename}")
    for filename, expected in freeze["model_files"].items():
        if digest(model_dir / filename) != expected:
            raise ValueError(f"Pinned model file changed: {filename}")
    relative = freeze_path.resolve().relative_to(root.resolve())
    committed = subprocess.check_output(
        ["git", "show", f"{commit}:{relative.as_posix()}"], cwd=root
    )
    if committed != freeze_path.read_bytes():
        raise ValueError("Provided commit does not contain this freeze")
    return freeze


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--freeze-commit", required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Refusing to overwrite an external run")
    freeze = verify_freeze(args.root, args.freeze, args.model_dir, args.freeze_commit)
    public = PublicBundle.model_validate_json((args.root / freeze["public_path"]).read_text())
    if public.digest() != freeze["public_digest"]:
        raise ValueError("Frozen public digest does not match")
    args.out.mkdir(parents=True)
    started = datetime.now(UTC).isoformat()
    timer = monotonic()
    print(f"Starting frozen external retrieval: {len(public.queries)} claims", flush=True)
    encoder = BGE(model_dir=args.model_dir)

    def encode(texts: list[str]) -> np.ndarray:
        print(f"Encoding {len(texts)} distinct documents and instructed claims", flush=True)
        vectors = encoder.encode(texts)
        # rank_bundle supplies exactly this ordered sequence. Replay verifies it.
        np.savez_compressed(args.out / "embeddings.npz", vectors=vectors)
        (args.out / "embedding-input-digest.txt").write_text(
            sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest() + "\n"
        )
        print("Embeddings saved; ranking the full corpus", flush=True)
        return vectors

    run = rank_bundle(public, encode=encode)
    ranking_path = args.out / "rankings.json"
    ranking_path.write_text(run.model_dump_json(indent=2) + "\n")
    # Labels are opened only after all rankings have been persisted.
    from sanad.evaluation.external import score_external

    labels = json.loads((args.root / freeze["labels_path"]).read_text())
    metrics = score_external(run, public, labels)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    provenance = {
        "dataset": "original SciFact development split",
        "freeze_commit": args.freeze_commit,
        "freeze_sha256": digest(args.freeze),
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": monotonic() - timer,
        "public_digest": public.digest(),
        "ranking_sha256": digest(ranking_path),
        "embedding_sha256": digest(args.out / "embeddings.npz"),
        "python": platform.python_version(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "torch", "transformers", "tokenizers", "pydantic")
        },
        "label_access": (
            "Scorer loaded labels after writing rankings; encoder and ranker saw public input only."
        ),
        "limits": (
            "Public benchmark; prior model exposure not excluded. No project-specific adaptation."
        ),
    }
    (args.out / "run-provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(metrics["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
