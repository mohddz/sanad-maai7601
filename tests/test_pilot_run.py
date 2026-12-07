"""Pilot freeze safety and offline runner integration using invented records."""

import json
from hashlib import sha256

import numpy as np
import pytest

from sanad.evaluation import pilot_run
from sanad.public import Case, Passage, PublicBundle, Query


def fixture_files(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot_run, "ROOT", tmp_path)
    public = PublicBundle(
        cases=[
            Case(
                case_id="case",
                passages=[
                    Passage(passage_id="a", text="Pump paused pending inspection."),
                    Passage(passage_id="b", text="Weather was clear at the depot."),
                ],
            )
        ],
        queries=[Query(query_id="query", case_id="case", text="Why was the pump paused?")],
    )
    public_path = tmp_path / "public.json"
    public_path.write_text(public.model_dump_json())
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(
        json.dumps(
            {
                "public_digest": public.digest(),
                "metadata": {"human_validation": False},
                "items": [
                    {
                        "query_id": "query",
                        "case_id": "case",
                        "passage_id": p,
                        "label": label,
                        "rationale": "Invented test-only judgment",
                    }
                    for p, label in [("a", "sufficient"), ("b", "insufficient")]
                ],
            }
        )
    )
    for path in pilot_run.REQUIRED_FILES:
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("test-only frozen dependency")
    freeze = {
        "status": "exploratory AI-only",
        "human_validation": False,
        "public_digest": public.digest(),
        "settings": pilot_run.EXPECTED_SETTINGS,
        "files": {
            str(path.relative_to(tmp_path)): sha256(path.read_bytes()).hexdigest()
            for path in [
                public_path,
                labels_path,
                *(tmp_path / name for name in pilot_run.REQUIRED_FILES),
            ]
        },
    }
    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text(json.dumps(freeze))
    model_dir = tmp_path / "local-model"
    model_dir.mkdir()
    return public_path, labels_path, freeze_path, model_dir, tmp_path / "out"


def test_hash_tampering_is_rejected_before_model_construction(tmp_path, monkeypatch):
    paths = fixture_files(tmp_path, monkeypatch)
    paths[0].write_text(paths[0].read_text() + " ")

    def forbidden_model(*args):
        pytest.fail("Model must not be constructed before all hashes pass")

    monkeypatch.setattr(pilot_run, "BGE", forbidden_model)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pilot_run.run_pilot(*paths)
    assert not paths[-1].exists()


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("status", "confirmatory", "status"),
        ("human_validation", True, "human_validation"),
        ("public_digest", "wrong", "public_digest"),
        ("settings", {}, "settings"),
    ],
)
def test_freeze_claims_and_digest_are_enforced(tmp_path, monkeypatch, field, value, error):
    paths = fixture_files(tmp_path, monkeypatch)
    freeze = json.loads(paths[2].read_text())
    freeze[field] = value
    paths[2].write_text(json.dumps(freeze))
    with pytest.raises(ValueError, match=error):
        pilot_run.validate_freeze(*paths[:3])


def test_every_frozen_path_must_be_inside_root_and_inputs_covered(tmp_path, monkeypatch):
    paths = fixture_files(tmp_path, monkeypatch)
    freeze = json.loads(paths[2].read_text())
    freeze["files"]["../outside"] = "0" * 64
    paths[2].write_text(json.dumps(freeze))
    with pytest.raises(ValueError, match="inside the repository"):
        pilot_run.validate_freeze(*paths[:3])
    del freeze["files"]["../outside"]
    del freeze["files"]["labels.json"]
    paths[2].write_text(json.dumps(freeze))
    with pytest.raises(ValueError, match="both be covered"):
        pilot_run.validate_freeze(*paths[:3])


def test_offline_run_records_actual_methods_settings_and_provenance(tmp_path, monkeypatch):
    paths = fixture_files(tmp_path, monkeypatch)
    constructed = []

    class FakeLocalBGE:
        def __init__(self, model_dir):
            constructed.append(model_dir)

        def encode(self, texts):
            return np.array([[1.0, 0.0] for _ in texts])

    monkeypatch.setattr(pilot_run, "BGE", FakeLocalBGE)
    provenance = pilot_run.run_pilot(*paths)
    assert constructed == [paths[3]]
    assert provenance["status"] == "exploratory AI-only"
    assert provenance["methods"] == ["bm25", "bge", "hybrid"]
    assert provenance["settings"] == pilot_run.EXPECTED_SETTINGS
    assert provenance["freeze_sha256"] == sha256(paths[2].read_bytes()).hexdigest()
    assert provenance["timing_guarantee"] is False
    assert provenance["elapsed_seconds"] >= 0
    assert provenance["started_at_utc"] <= provenance["completed_at_utc"]
    assert set(provenance["dependencies"]) == {
        "numpy",
        "torch",
        "transformers",
        "tokenizers",
        "pydantic",
    }
    assert {p.name for p in paths[-1].iterdir()} == {
        "rankings.json",
        "metrics.json",
        "run-provenance.json",
    }
    run = json.loads((paths[-1] / "rankings.json").read_text())
    assert {row["method"] for row in run["rankings"]} == {"bm25", "bge", "hybrid"}
    assert json.loads((paths[-1] / "metrics.json").read_text())
    with pytest.raises(ValueError, match="already exist"):
        pilot_run.run_pilot(*paths)
    assert len(constructed) == 1
