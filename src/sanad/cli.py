"""Command line: `sanad simulate`, `sanad show`."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console
from rich.table import Table

from sanad.benchmark import MANIFEST, GoldBundle, Split, build_benchmark
from sanad.config import load_faults, load_island
from sanad.evaluation.retrieval import score_run
from sanad.island.exercise import run_exercise
from sanad.public import PublicBundle
from sanad.retrieval import BGE, METHODS, Run, rank_bundle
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


@app.command("build-benchmark")
def benchmark(out: Path = Path("runs/benchmark"), manifest: Path = MANIFEST) -> None:
    """Build disjoint public and gold files for development and test."""
    counts = build_benchmark(out, manifest)
    console.print(f"Wrote {counts} cases to {out}")


@app.command()
def rank(
    public: Path,
    out: Path,
    methods: Literal["all", "bm25"] = "all",
    model_dir: Path | None = None,
) -> None:
    """Rank passages using the public JSON alone."""
    bundle = PublicBundle.model_validate_json(public.read_text(encoding="utf-8"))
    model = BGE(model_dir) if methods == "all" else None
    run = rank_bundle(bundle, METHODS, model.encode) if model else rank_bundle(bundle, ("bm25",))
    run.settings["dependencies"] = {"numpy": version("numpy")}
    if model is not None:
        run.settings["dependencies"].update(
            {name: version(name) for name in ("torch", "transformers", "tokenizers")}
        )
    out.write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8")
    console.print(f"Wrote {len(run.rankings)} rankings to {out}")


@app.command()
def score(rankings: Path, gold: Path, out: Path) -> None:
    """Score a saved ranking file against separate gold labels."""
    run = Run.model_validate_json(rankings.read_text(encoding="utf-8"))
    labels = GoldBundle.model_validate_json(gold.read_text(encoding="utf-8"))
    results = score_run(run, labels)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    console.print(results["summary"])


@app.command()
def experiment(
    split: Split = "dev", out: Path = Path("runs/benchmark"), model_dir: Path | None = None
) -> None:
    """Regenerate, rank and score one split with all three methods."""
    benchmark(out, MANIFEST)
    folder = out / split
    rank(folder / "public.json", folder / "rankings.json", "all", model_dir)
    score(folder / "rankings.json", folder / "gold.json", folder / "metrics.json")


if __name__ == "__main__":
    app()
