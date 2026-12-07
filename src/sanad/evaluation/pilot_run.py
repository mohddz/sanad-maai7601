"""Run the exploratory AI-only pilot after verifying its explicit freeze record.

No model downloads occur: --model-dir must name a local pinned BGE checkpoint.
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

from sanad.config import ROOT
from sanad.evaluation.pilot import PilotLabels, score_pilot
from sanad.public import PublicBundle
from sanad.retrieval import (
    BGE,
    BGE_MODEL,
    BGE_PREFIX,
    BGE_REVISION,
    BM25_B,
    BM25_K1,
    METHODS,
    REVIEW_BUDGET,
    RRF_K,
    rank_bundle,
)

STATUS = "exploratory AI-only"
EXPECTED_SETTINGS = {
    "review_budget": REVIEW_BUDGET,
    "tie_breaker": "passage_id ascending",
    "bm25": {"k1": BM25_K1, "b": BM25_B},
    "bge": {"model": BGE_MODEL, "revision": BGE_REVISION, "query_prefix": BGE_PREFIX},
    "rrf_constant": RRF_K,
}
REQUIRED_FILES = {
    "src/sanad/retrieval.py",
    "src/sanad/public.py",
    "src/sanad/evaluation/pilot.py",
    "src/sanad/evaluation/pilot_run.py",
    "uv.lock",
}


def _hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def validate_freeze(public_path: Path, labels_path: Path, freeze_path: Path) -> tuple:
    """Validate every frozen file and the explicit inputs before constructing a model."""
    freeze_bytes = freeze_path.read_bytes()
    freeze = json.loads(freeze_bytes)
    if not isinstance(freeze, dict) or freeze.get("status") != STATUS:
        raise ValueError(f"Freeze status must be {STATUS!r}")
    files = freeze.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Freeze must include a nonempty files SHA-256 mapping")
    if not REQUIRED_FILES <= files.keys():
        raise ValueError("Freeze is missing required retrieval, scoring or dependency files")
    if freeze.get("settings") != EXPECTED_SETTINGS:
        raise ValueError("Freeze settings must match unchanged BM25, BGE and RRF settings")
    if freeze.get("human_validation") is not False:
        raise ValueError("Freeze must explicitly state human_validation false")
    verified = set()
    for relative, digest in files.items():
        if not isinstance(relative, str) or Path(relative).is_absolute():
            raise ValueError("Frozen paths must be relative to the repository root")
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT.resolve()):
            raise ValueError("Frozen paths must remain inside the repository")
        if not isinstance(digest, str) or len(digest) != 64 or _hash(path) != digest:
            raise ValueError(f"Frozen file SHA-256 mismatch: {relative}")
        verified.add(path)
    if not {public_path.resolve(), labels_path.resolve()} <= verified:
        raise ValueError("Public and labels inputs must both be covered by freeze.files")
    public = PublicBundle.model_validate_json(public_path.read_bytes())
    labels = PilotLabels.model_validate_json(labels_path.read_bytes())
    if freeze.get("public_digest") != public.digest():
        raise ValueError("Freeze public_digest does not match the public bundle")
    if labels.public_digest != public.digest():
        raise ValueError("Label public_digest does not match the public bundle")
    return public, labels, freeze, sha256(freeze_bytes).hexdigest()


def run_pilot(
    public_path: Path, labels_path: Path, freeze_path: Path, model_dir: Path, out: Path
) -> dict:
    """Run unchanged retrieval methods; report measured elapsed time, never an estimate."""
    started = datetime.now(UTC).isoformat()
    clock = perf_counter()
    public, labels, freeze, freeze_digest = validate_freeze(public_path, labels_path, freeze_path)
    if not model_dir.is_dir():
        raise ValueError("model-dir must name an existing local pinned BGE checkpoint")
    names = ("rankings.json", "metrics.json", "run-provenance.json")
    if any((out / name).exists() for name in names):
        raise ValueError("Output artifacts already exist; choose a new output directory")
    model = BGE(model_dir)
    run = rank_bundle(public, METHODS, model.encode)
    if run.settings != freeze["settings"]:
        raise ValueError("Actual ranker settings differ from the freeze")
    metrics = score_pilot(public, labels, run)
    dependencies = {}
    for name in ("numpy", "torch", "transformers", "tokenizers", "pydantic"):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = "not installed"
    provenance = {
        "status": STATUS,
        "interpretation": "Exploratory AI-only pilot; not independent human validation",
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": perf_counter() - clock,
        "timing_scope": (
            "Freeze validation, local model loading, ranking and scoring; excludes output writes"
        ),
        "timing_guarantee": False,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": dependencies,
        "freeze_sha256": freeze_digest,
        "frozen_files": freeze["files"],
        "public_digest": public.digest(),
        "methods": list(METHODS),
        "settings": run.settings,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / names[0]).write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (out / names[1]).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (out / names[2]).write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        run_pilot(args.public, args.labels, args.freeze, args.model_dir, args.out)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Exploratory AI-only pilot artifacts written to {args.out}")


if __name__ == "__main__":
    main()
