"""Shared record schema: everything the island writes and the learning loop reads."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class EventKind(StrEnum):
    RAIN = "rain"
    ZONE_STATE = "zone_state"
    CALL = "call"
    REQUEST = "request"
    APPROVAL = "approval"
    DISPATCH = "dispatch"
    ARRIVAL = "arrival"
    ROAD = "road"
    SHELTER = "shelter"
    REPORT = "report"


class Event(BaseModel):
    """One entry in an exercise record. `text` is what an analyst would read (a call transcript,
    a log line); `data` is the structured truth the simulator knows."""

    id: str
    time: datetime
    kind: EventKind
    actor: str
    text: str = ""
    language: str = "en"
    data: dict[str, Any] = Field(default_factory=dict)


class GroundTruth(BaseModel):
    """Known to the simulator, hidden from the learning loop."""

    seed: int
    faults: list[str]
    event_faults: dict[str, list[str]] = Field(
        default_factory=dict, description="event id -> fault ids that caused or delayed it"
    )
    outcomes: dict[str, float] = Field(default_factory=dict)


class ExerciseRecord(BaseModel):
    exercise_id: str
    events: list[Event]
    truth: GroundTruth

    def public_view(self) -> list[Event]:
        """What the learning loop is allowed to see."""
        return self.events


# --- Learning-loop outputs -------------------------------------------------------------------


class Evidence(BaseModel):
    event_id: str
    quote: str = ""


class CapabilityGap(BaseModel):
    capability: str
    expected: str
    actual: str
    evidence: list[Evidence]


class Cause(BaseModel):
    description: str
    capability: str
    evidence: list[Evidence]
    confidence: float = Field(ge=0.0, le=1.0)
    matched_fault: str | None = Field(
        default=None, description="filled only by the evaluator, never by the learning loop"
    )


class CorrectiveAction(BaseModel):
    cause: str
    action: str
    owner: str
    plan_change: dict[str, Any] = Field(
        default_factory=dict, description="machine-applicable change to the island config / SOP"
    )
    status: str = "proposed"
