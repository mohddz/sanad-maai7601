"""O4: turn validated causes into owned corrective actions and machine-applicable plan changes."""

from __future__ import annotations

from sanad.schema import Cause, CorrectiveAction


def propose_actions(causes: list[Cause]) -> list[CorrectiveAction]:
    raise NotImplementedError(
        "Planned: map each validated cause to an owner and a config/SOP change."
    )


def apply_plan_changes(config: dict, actions: list[CorrectiveAction]) -> dict:
    """O5 support: a new island config with the accepted plan changes applied, for the re-run."""
    raise NotImplementedError("Planned: apply plan_change dicts to a deep copy of the config.")
