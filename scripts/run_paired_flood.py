"""Rank a frozen public packet; no relevance labels are joined in this process.

Requires a cached pinned model for inference, or the recorded vectors for replay.
All freeze entries are verified before either path. Existing outputs are refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from sanad.public import PublicBundle
from sanad.retrieval import BGE, METHODS, rank_bundle

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_freeze(freeze_path: Path, public_path: Path) -> dict:
    freeze = json.loads(freeze_path.read_text())
    if freeze.get("status") != "prospective paired-decision AI-only audit":
        raise ValueError("Unexpected freeze status")
    files = freeze["files"]
    required = {
        "src/sanad/retrieval.py",
        "src/sanad/public.py",
        "uv.lock",
        "src/sanad/evaluation/paired_flood.py",
        "scripts/run_paired_flood.py",
    }
    if not required <= files.keys():
        raise ValueError("Freeze lacks required code/environment files")
    for relative, expected in files.items():
        path = (ROOT / relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(ROOT):
            raise ValueError("Frozen path outside repository")
        if digest(path) != expected:
            raise ValueError(f"Changed frozen file: {relative}")
    if str(public_path.resolve().relative_to(ROOT)) not in files:
        raise ValueError("Public packet is not frozen")
    return freeze


def run(public_path: Path, freeze_path: Path, out: Path, model_dir=None, replay=None) -> dict:
    started = datetime.now(UTC).isoformat()
    clock = perf_counter()
    freeze = validate_freeze(freeze_path, public_path)
    if out.exists():
        raise ValueError("Choose a new output directory; existing runs cannot be overwritten")
    public = PublicBundle.model_validate_json(public_path.read_bytes())
    packages = (
        ("numpy", "pydantic")
        if replay
        else ("numpy", "pydantic", "torch", "transformers", "tokenizers", "safetensors")
    )
    for package in packages:
        expected = freeze.get("dependencies", {}).get(package)
        if expected is not None and version(package) != expected:
            raise ValueError(f"Runtime dependency differs from freeze: {package}")
    captured = {}
    if replay is not None:
        names = json.loads((replay / "embedding-texts.json").read_text())
        vectors = np.load(replay / "embeddings.npz", allow_pickle=False)["vectors"]
        if len(names) != len(vectors) or len(set(names)) != len(names):
            raise ValueError("Duplicate or missing recorded vectors")
        table = dict(zip(names, vectors, strict=True))

        def encode(texts):
            return np.stack([table[t] for t in texts])

    else:
        if model_dir is None:
            raise ValueError("A cached model directory is required for inference")
        for relative, expected in freeze["model_snapshot"]["files"].items():
            if digest(model_dir / relative) != expected:
                raise ValueError(f"Pinned model/tokenizer file mismatch: {relative}")
        model = BGE(model_dir)

        def encode(texts):
            values = model.encode(texts)
            captured.update(texts=texts, vectors=values)
            return values

    rankings = rank_bundle(public, METHODS, encode)
    if rankings.settings != freeze["settings"]:
        raise ValueError("Runtime settings differ from published freeze")
    out.mkdir(parents=True)
    (out / "rankings.json").write_text(rankings.model_dump_json(indent=2) + "\n")
    if captured:
        (out / "embedding-texts.json").write_text(json.dumps(captured["texts"], indent=2) + "\n")
        np.savez_compressed(out / "embeddings.npz", vectors=captured["vectors"])
    provenance = {
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": perf_counter() - clock,
        "mode": "recorded-vector replay" if replay else "pinned local encoder inference",
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "freeze_sha256": digest(freeze_path),
        "public_sha256": digest(public_path),
        "public_digest": public.digest(),
        "settings": rankings.settings,
        "python": platform.python_version(),
        "dependencies": {
            name: version(name)
            for name in (
                ("numpy", "pydantic") if replay else ("numpy", "pydantic", "torch", "transformers")
            )
        },
        "rankings_sha256": digest(out / "rankings.json"),
        "human_validation": False,
        "timing_limit": "Local execution timing; not independently timestamped or a speed study.",
    }
    (out / "run-provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model-dir", type=Path)
    mode.add_argument("--replay", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(run(args.public, args.freeze, args.out, args.model_dir, args.replay), indent=2)
    )


if __name__ == "__main__":
    main()
