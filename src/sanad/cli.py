"""Command line: `sanad simulate`, `sanad show`."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from sanad.config import load_faults, load_island
from sanad.island.exercise import run_exercise
from sanad.schema import ExerciseRecord

app = typer.Typer(no_args_is_help=True, add_completion=False)
console = Console()


@app.command()
def simulate(
    seed: int = typer.Option(0, help="Random seed; same seed and faults give the same exercise."),
    fault: list[str] = typer.Option([], "--fault", "-f", help="Fault id to inject (repeatable)."),
    out: Path = typer.Option(Path("runs"), help="Output directory."),
) -> None:
    """Run one flood exercise and write the analyst view and the hidden ground truth separately."""
    record = run_exercise(load_island(), load_faults(), fault, seed)
    run_dir = out / record.exercise_id
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "events.jsonl").open("w", encoding="utf-8") as f:
        for e in record.public_view():
            f.write(e.model_dump_json() + "\n")
    (run_dir / "truth.json").write_text(record.truth.model_dump_json(indent=2), encoding="utf-8")
    console.print(f"[bold]{record.exercise_id}[/]: {len(record.events)} events -> {run_dir}")
    _outcomes_table(record)


@app.command()
def show(run_dir: Path) -> None:
    """Print the outcomes of a saved run."""
    truth = json.loads((run_dir / "truth.json").read_text(encoding="utf-8"))
    table = Table("outcome", "value")
    for k, v in truth["outcomes"].items():
        table.add_row(k, f"{v:g}")
    console.print(table)


def _outcomes_table(record: ExerciseRecord) -> None:
    table = Table("outcome", "value")
    for k, v in record.truth.outcomes.items():
        table.add_row(k, f"{v:g}")
    console.print(table)


if __name__ == "__main__":
    app()
