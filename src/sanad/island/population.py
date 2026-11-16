"""Synthesized census: households with language, vulnerability and calling behaviour.

Behaviour is rule-based for now. The LLM layer (planned) turns each household's situation into a
call transcript in its own language and adds behavioural variety; the census stays the ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class Household:
    id: str
    zone: str
    language: str
    vulnerable: bool
    calls_when_in_need: bool
    in_need_since: int | None = None
    helped_at: int | None = None
    called_at: int | None = None


def synthesize(config: dict[str, Any], seed: int) -> list[Household]:
    rng = np.random.default_rng(seed + 1)
    census = config["census"]
    langs = list(census["languages"])
    probs = np.asarray(list(census["languages"].values()), dtype=float)
    probs /= probs.sum()
    households: list[Household] = []
    for town in config["towns"]:
        for zone in town["zones"]:
            for i in range(zone["households"]):
                households.append(
                    Household(
                        id=f"{zone['id']}-h{i:02d}",
                        zone=zone["id"],
                        language=str(rng.choice(langs, p=probs)),
                        vulnerable=bool(rng.random() < census["share_vulnerable"]),
                        calls_when_in_need=bool(rng.random() < census["share_calls_when_in_need"]),
                    )
                )
    return households
