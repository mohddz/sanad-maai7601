"""O2: assess capabilities against the SOPs (expected vs. actual)."""

from __future__ import annotations

from sanad.schema import CapabilityGap, Event


def assess(events: list[Event], sop: dict) -> list[CapabilityGap]:
    raise NotImplementedError(
        "Planned: compare response times and decisions with the SOP thresholds."
    )
