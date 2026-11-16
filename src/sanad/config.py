"""Load the island and fault configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_island(path: Path | None = None) -> dict[str, Any]:
    return load_yaml(path or CONFIGS / "island.yaml")


def load_faults(path: Path | None = None) -> dict[str, dict[str, Any]]:
    return {f["id"]: f for f in load_yaml(path or CONFIGS / "faults.yaml")["faults"]}
