"""Frozen inference must reject changed model/configuration before loading it."""

import json
from unittest.mock import patch

import pytest

from sanad.evaluation.external_run import digest, verify_freeze


@pytest.fixture
def frozen(tmp_path):
    (tmp_path / "public.json").write_text("public input")
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "bert"}')
    freeze = tmp_path / "freeze.json"
    freeze.write_text(
        json.dumps(
            {
                "status": "external original-SciFact-dev; no tuning",
                "files": {"public.json": digest(tmp_path / "public.json")},
                "model_files": {"config.json": digest(model / "config.json")},
            }
        )
    )
    return tmp_path, freeze, model


def test_changed_tokenizer_or_config_rejected_before_git_or_model(frozen):
    root, freeze, model = frozen
    (model / "config.json").write_text('{"model_type": "other"}')
    with patch("sanad.evaluation.external_run.subprocess.check_output") as git:
        with pytest.raises(ValueError, match="model file changed"):
            verify_freeze(root, freeze, model, "abc")
        git.assert_not_called()


def test_changed_public_input_rejected(frozen):
    root, freeze, model = frozen
    (root / "public.json").write_text("different collection")
    with pytest.raises(ValueError, match="Frozen input changed"):
        verify_freeze(root, freeze, model, "abc")


def test_freeze_must_exist_at_the_recorded_commit(frozen):
    root, freeze, model = frozen
    with patch(
        "sanad.evaluation.external_run.subprocess.check_output", return_value=b"different freeze"
    ):
        with pytest.raises(ValueError, match="does not contain this freeze"):
            verify_freeze(root, freeze, model, "abc")


def test_matching_freeze_validates(frozen):
    root, freeze, model = frozen
    with patch(
        "sanad.evaluation.external_run.subprocess.check_output", return_value=freeze.read_bytes()
    ):
        assert verify_freeze(root, freeze, model, "abc")["files"]
