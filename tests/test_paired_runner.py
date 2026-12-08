"""Freeze rejection and public-vector replay work without loading a model."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from sanad.public import Case, Passage, PublicBundle, Query
from sanad.retrieval import BGE_PREFIX, rank_bundle

spec = importlib.util.spec_from_file_location(
    "paired_runner", Path(__file__).parents[1] / "scripts/run_paired_flood.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def fixture_files(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    bundle = PublicBundle(
        cases=[
            Case(
                case_id="c",
                passages=[
                    Passage(passage_id="p1", text="Pump held because the bridge closed."),
                    Passage(passage_id="p2", text="Pump sent via the eastern depot."),
                ],
            )
        ],
        queries=[Query(query_id="q", case_id="c", text="Why was the pump held?")],
    )
    public = tmp_path / "public.json"
    public.write_text(bundle.model_dump_json(indent=2) + "\n")
    required = [
        "src/sanad/retrieval.py",
        "src/sanad/public.py",
        "uv.lock",
        "src/sanad/evaluation/paired_flood.py",
        "scripts/run_paired_flood.py",
    ]
    for relative in required:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("frozen fixture")
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    expected = rank_bundle(bundle, encode=lambda texts: vectors)
    freeze = tmp_path / "freeze.json"
    freeze.write_text(
        json.dumps(
            {
                "status": "prospective paired-decision AI-only audit",
                "files": {r: runner.digest(tmp_path / r) for r in [*required, "public.json"]},
                "settings": expected.settings,
            }
        )
    )
    cache = tmp_path / "recorded"
    cache.mkdir()
    (cache / "embedding-texts.json").write_text(
        json.dumps(
            [p.text for p in bundle.cases[0].passages] + [BGE_PREFIX + bundle.queries[0].text]
        )
    )
    np.savez_compressed(cache / "embeddings.npz", vectors=vectors)
    return public, freeze, cache, expected


def test_changed_frozen_input_is_rejected_before_inference(tmp_path, monkeypatch):
    public, freeze, _, _ = fixture_files(tmp_path, monkeypatch)
    public.write_text(public.read_text() + " ")
    with pytest.raises(ValueError, match="Changed frozen file"):
        runner.validate_freeze(freeze, public)


def test_recorded_public_vectors_reproduce_rankings_without_model(tmp_path, monkeypatch):
    public, freeze, cache, expected = fixture_files(tmp_path, monkeypatch)
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **k: "fixture\n")
    out = tmp_path / "replay"
    provenance = runner.run(public, freeze, out, replay=cache)
    assert (out / "rankings.json").read_text() == expected.model_dump_json(indent=2) + "\n"
    assert provenance["mode"] == "recorded-vector replay"
    with pytest.raises(ValueError, match="existing runs"):
        runner.run(public, freeze, out, replay=cache)


def test_freeze_cannot_reach_outside_repository(tmp_path, monkeypatch):
    public, freeze, _, _ = fixture_files(tmp_path, monkeypatch)
    data = json.loads(freeze.read_text())
    data["files"]["../outside"] = "0" * 64
    freeze.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="outside repository"):
        runner.validate_freeze(freeze, public)
