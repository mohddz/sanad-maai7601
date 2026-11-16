"""Hidden faults: latent weaknesses injected into an exercise, drawn from real flood inquiries."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ActiveFaults:
    """Effects of the injected faults, each value paired with the fault id that causes it."""

    ids: list[str] = field(default_factory=list)
    believed_stock_offset: dict[str, tuple[int, str]] = field(default_factory=dict)
    approval_delay_h: dict[str, tuple[int, str]] = field(default_factory=dict)
    wrong_authority_bounce_h: dict[str, tuple[int, str]] = field(default_factory=dict)

    @classmethod
    def from_catalogue(cls, catalogue: dict[str, dict[str, Any]], ids: list[str]) -> ActiveFaults:
        active = cls(ids=list(ids))
        for fid in ids:
            effect = catalogue[fid]["effect"]
            res = effect["resource"]
            match effect["kind"]:
                case "believed_stock_offset":
                    active.believed_stock_offset[res] = (effect["offset"], fid)
                case "approval_delay":
                    active.approval_delay_h[res] = (effect["hours"], fid)
                case "wrong_authority":
                    active.wrong_authority_bounce_h[res] = (effect["bounce_h"], fid)
                case kind:
                    raise ValueError(f"unknown fault effect {kind!r} in {fid}")
        return active

    def delay_for(self, resource: str) -> tuple[int, list[str]]:
        """Extra hours before a resource can move, and which fault ids caused them."""
        hours, causes = 0, []
        for effects in (self.approval_delay_h, self.wrong_authority_bounce_h):
            if resource in effects:
                h, fid = effects[resource]
                hours += h
                causes.append(fid)
        return hours, causes

    def believed_stock(self, resource: str, true_stock: int) -> tuple[int, str | None]:
        offset, fid = self.believed_stock_offset.get(resource, (0, None))
        return true_stock + offset, fid
