"""Run one flood exercise on the island and write its record.

Residents call when their zone floods, the ops room requests a resource per call, civil defence
dispatches when stock allows, and injected faults delay or block the response. Every event the
analyst sees is written to the record; which fault touched which event is kept in the ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sanad.island.faults import ActiveFaults
from sanad.island.population import Household, synthesize
from sanad.island.world import World
from sanad.schema import Event, EventKind, ExerciseRecord, GroundTruth

JOB_HOURS = 3  # a dispatched unit is busy this long before it can be reused


@dataclass
class Request:
    household: Household
    resource: str
    hour: int
    promised_logged: bool = False


class Exercise:
    def __init__(
        self, config: dict[str, Any], catalogue: dict[str, dict], faults: list[str], seed: int
    ) -> None:
        self.config = config
        self.seed = seed
        self.world = World.build(config, seed)
        self.households = synthesize(config, seed)
        self.faults = ActiveFaults.from_catalogue(catalogue, faults)
        self.start = datetime.fromisoformat(config["start"])
        self.resources = {r["id"]: r for r in config["resources"]}
        self.busy_until: dict[str, list[int]] = {r: [] for r in self.resources}
        self.pending: list[Request] = []
        self.arrivals: list[
            tuple[int, Household, str, str]
        ] = []  # (hour, household, resource, dispatch id)
        self.events: list[Event] = []
        self.event_faults: dict[str, list[str]] = {}
        self._road_open = True

    # -- record helpers ------------------------------------------------------------------------

    def _emit(
        self,
        hour: int,
        kind: EventKind,
        actor: str,
        text: str,
        faults: list[str] | None = None,
        language: str = "en",
        **data: Any,
    ) -> str:
        eid = f"e{len(self.events) + 1:04d}"
        self.events.append(
            Event(
                id=eid,
                time=self.start + timedelta(hours=hour),
                kind=kind,
                actor=actor,
                text=text,
                language=language,
                data=data,
            )
        )
        if faults:
            self.event_faults[eid] = sorted(set(faults))
        return eid

    # -- simulation ----------------------------------------------------------------------------

    def run(self) -> ExerciseRecord:
        hours = self.config["hours"]
        for h in range(hours):
            self.world.step(h)
            self._roads(h)
            self._residents(h)
            self._dispatch(h)
            self._arrive(h)
        truth = GroundTruth(
            seed=self.seed,
            faults=self.faults.ids,
            event_faults=self.event_faults,
            outcomes=self._outcomes(hours),
        )
        return ExerciseRecord(
            exercise_id=f"seed{self.seed}-{'+'.join(self.faults.ids) or 'nofault'}",
            events=self.events,
            truth=truth,
        )

    def _roads(self, h: int) -> None:
        if self.world.road_open != self._road_open:
            self._road_open = self.world.road_open
            state = "reopened" if self._road_open else "closed by flooding"
            self._emit(
                h,
                EventKind.ROAD,
                "police",
                f"Road to the hill village {state}.",
                open=self._road_open,
            )

    def _residents(self, h: int) -> None:
        in_need = {z.id: z for z in self.world.zones_in_need()}
        for hh in self.households:
            if hh.zone not in in_need or hh.helped_at is not None:
                continue
            if hh.in_need_since is None:
                hh.in_need_since = h
            if hh.calls_when_in_need and hh.called_at is None:
                hh.called_at = h
                depth = round(in_need[hh.zone].depth_cm)
                # Placeholder text; the LLM resident agent will write the transcript in hh.language.
                self._emit(
                    h,
                    EventKind.CALL,
                    hh.id,
                    f"Caller in {hh.zone} reports water at about {depth} cm"
                    + (" and a vulnerable person in the household." if hh.vulnerable else "."),
                    language=hh.language,
                    zone=hh.zone,
                    depth_cm=depth,
                    vulnerable=hh.vulnerable,
                )
                resource = "boat" if hh.vulnerable else "pump"
                self.pending.append(Request(hh, resource, h))
                self._emit(
                    h,
                    EventKind.REQUEST,
                    "ops_room",
                    f"Ops room requests a {resource} for {hh.id}.",
                    resource=resource,
                    household=hh.id,
                )

    def _free_units(self, resource: str, h: int) -> int:
        self.busy_until[resource] = [t for t in self.busy_until[resource] if t > h]
        return self.resources[resource]["stock"] - len(self.busy_until[resource])

    def _dispatch(self, h: int) -> None:
        still_pending: list[Request] = []
        for req in self.pending:
            res = req.resource
            free = self._free_units(res, h)
            believed, inv_fault = self.faults.believed_stock(res, self.resources[res]["stock"])
            if free <= 0:
                believed_free = believed - len(self.busy_until[res])
                if believed_free > 0 and not req.promised_logged:
                    req.promised_logged = True
                    self._emit(
                        h,
                        EventKind.DISPATCH,
                        "civil_defence",
                        f"Register shows {believed_free} {res}(s) available; {res} promised "
                        f"for {req.household.id}, but none can be released.",
                        faults=[inv_fault] if inv_fault else None,
                        resource=res,
                        household=req.household.id,
                        released=False,
                    )
                still_pending.append(req)
                continue
            delay, delay_faults = self.faults.delay_for(res)
            mobilise = self.resources[res]["mobilise_h"]
            eta = h + mobilise + delay
            self.busy_until[res].append(eta + JOB_HOURS)
            did = self._emit(
                h,
                EventKind.DISPATCH,
                "civil_defence",
                f"{res.capitalize()} released for {req.household.id}, "
                f"expected on scene in {mobilise + delay} h.",
                faults=delay_faults,
                resource=res,
                household=req.household.id,
                released=True,
                eta_h=mobilise + delay,
            )
            self.arrivals.append((eta, req.household, res, did))
        self.pending = still_pending

    def _arrive(self, h: int) -> None:
        waiting = []
        for eta, hh, res, did in self.arrivals:
            zone = self.world.zones[hh.zone]
            if eta > h or (res == "pump" and not self.world.reachable(zone)):
                waiting.append((eta, hh, res, did))
                continue
            hh.helped_at = h
            faults = self.event_faults.get(did, [])
            self._emit(
                h,
                EventKind.ARRIVAL,
                "civil_defence",
                f"{res.capitalize()} arrived at {hh.id}.",
                faults=faults,
                resource=res,
                household=hh.id,
                waited_h=h - (hh.in_need_since or h),
            )
        self.arrivals = waiting

    def _outcomes(self, hours: int) -> dict[str, float]:
        need = [hh for hh in self.households if hh.in_need_since is not None]
        limit = self.config["sop"]["respond_within_h"]
        waits = [
            (hh.helped_at if hh.helped_at is not None else hours) - hh.in_need_since for hh in need
        ]
        return {
            "households_in_need": len(need),
            "households_helped": sum(hh.helped_at is not None for hh in need),
            "stranded_at_end": sum(hh.helped_at is None for hh in need),
            "hours_without_help": float(sum(waits)),
            "sop_breaches": sum(w > limit for w in waits),
        }


def run_exercise(
    config: dict[str, Any], catalogue: dict[str, dict], faults: list[str], seed: int
) -> ExerciseRecord:
    return Exercise(config, catalogue, faults, seed).run()
