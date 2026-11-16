"""O3: propose root causes with cited evidence and a confidence score; flag unsupported findings."""

from __future__ import annotations

from sanad.schema import CapabilityGap, Cause, Event


def analyse(gaps: list[CapabilityGap], events: list[Event]) -> list[Cause]:
    raise NotImplementedError(
        "Planned: LLM proposes causes over retrieved evidence; an entailment check verifies each "
        "citation; uncertainty estimates set the confidence and the 'unsupported' flag."
    )
