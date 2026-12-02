# CLAUDE.md

Sanad is the MAAI7601 Applied NLP course project. In the full course workspace, the
[final project plan](../02%20-%20Final%20Report/final-project-plan.md) and
[LMS report brief](../02%20-%20Final%20Report/final-report-requirements.md) live beside this repository.
Every reported number must be reproducible at the commit named in the report.

## Final experiment

- Rank up to five passages with stable citations for a reviewer's question about a specific incident in English flood exercise logs. Run BM25, frozen `BAAI/bge-small-en-v1.5`, and equal-weight reciprocal rank fusion on identical passages and questions. Use MRR@5 on held-out paraphrased questions as the primary comparison and Hit@5 as a secondary measure.
- Pilot the evidence judgments and shared input format first. Build the benchmark and rankers, freeze labels, splits and settings, then run the held-out comparison. Save corpus counts, ranked citations, metrics and representative errors for the report and presentation.
- Treat the simulator as a source of controlled cases. Multilingual agents, timeline reconstruction, automatic cause claims, corrective actions, repeated exercises, real-inquiry benchmarking and fine-tuning are outside the current experiment.

## Commands

```bash
just install          # uv sync
just test             # pytest
just lint             # ruff check + format check (CI runs the same)
just simulate seed=N  # one exercise -> runs/<id>/{events.jsonl,truth.json}
```

## Rules

- **Branches:** `main` (submitted state) ← `dev` (integration) ← feature branches. Open PRs into
  `dev`; Claude may merge into `dev` once CI passes. **Only the author merges into `main`**; never
  push to, merge into or open-and-merge PRs against `main`. (The one exception was the bootstrap
  commit that created the repo, README and .gitignore only.)
- **Inference input:** use a dedicated allowlist export of analyst-visible text and opaque IDs. The
  current `ExerciseRecord.public_view()` and `events.jsonl` expose `Event.data`, and exercise paths
  can disclose injected fault IDs. Keep those fields and paths out of ranking, along with
  `truth.json`, `configs/faults.yaml`, `GroundTruth`, and the relevance labels. Verify that private
  fields and paths cannot change the ranking.
- **Evidence labels and splits:** record injection, activation, and textual discoverability as
  separate facts. Approval and routing delays currently appear as longer ETAs, which cannot
  distinguish the mechanisms. Label sufficient passages using visible records before model output
  is inspected. Assign each incident, all its variants, and each wording family to one split.
- **Reproduction:** the simulator is deterministic per seed. Record seeds, benchmark version,
  model revision, parameters and tie-breaking. Include a command that regenerates the results table.
- Numbers in `configs/island.yaml` are design assumptions; the report must present them as such.
- No secrets in the repo: `.env` is git-ignored; use `.env.example` for keys' names only.
