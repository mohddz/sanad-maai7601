"""O1: reconstruct an evidence-linked timeline of events, decisions and outcomes."""

from __future__ import annotations

from sanad.schema import Event


def reconstruct(events: list[Event]) -> list[dict]:
    """Planned: multilingual extraction from call transcripts and logs into timeline entries, each
    linked to the event ids it came from. Baseline: the structured events in time order."""
    return [
        {"time": e.time, "kind": e.kind, "summary": e.text, "evidence": [e.id]}
        for e in sorted(events, key=lambda e: e.time)
    ]
