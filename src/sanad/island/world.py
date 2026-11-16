"""World engine: deterministic flood physics per zone, roads, and resource stock.

Plain code, no LLM. Given a config and a seed, it always produces the same world.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Zone:
    id: str
    town: str
    households: int
    sensitivity: float
    drainage: float
    help_depth_cm: float
    depth_cm: float = 0.0

    def step(self, rain_mm: float) -> None:
        """One hour: drain a share of the water, add rain scaled by the zone's sensitivity."""
        self.depth_cm = max(0.0, self.depth_cm * self.drainage + rain_mm * self.sensitivity * 0.5)


@dataclass
class World:
    config: dict[str, Any]
    seed: int
    zones: dict[str, Zone] = field(default_factory=dict)
    rainfall: dict[str, np.ndarray] = field(default_factory=dict)
    road_open: bool = True

    @classmethod
    def build(cls, config: dict[str, Any], seed: int) -> World:
        rng = np.random.default_rng(seed)
        world = cls(config=config, seed=seed)
        for town in config["towns"]:
            for z in town["zones"]:
                world.zones[z["id"]] = Zone(
                    id=z["id"],
                    town=town["id"],
                    households=z["households"],
                    sensitivity=z["sensitivity"],
                    drainage=z["drainage"],
                    help_depth_cm=z["help_depth_cm"],
                )
        for town, series in config["rainfall_mm"].items():
            base = np.asarray(series, dtype=float)
            noise = rng.normal(1.0, 0.15, size=base.shape).clip(0.6, 1.4)
            world.rainfall[town] = base * noise
        return world

    def step(self, hour: int) -> None:
        for zone in self.zones.values():
            zone.step(float(self.rainfall[zone.town][hour]))
        cut = self.config.get("road_cutoff")
        if cut:
            self.road_open = self.zones[cut["via_zone"]].depth_cm < cut["depth_cm"]

    def zones_in_need(self) -> list[Zone]:
        return [z for z in self.zones.values() if z.depth_cm >= z.help_depth_cm]

    def reachable(self, zone: Zone) -> bool:
        cut = self.config.get("road_cutoff")
        return not (cut and zone.town == cut["town"] and not self.road_open)
