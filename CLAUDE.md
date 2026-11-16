# CLAUDE.md

Sanad: the MAAI7601 (Applied NLP) course project code. The course materials, proposal and report
live outside this repo, in the parent course folder (`MAAI7601/Project/`); the final-report brief is
`../02 - Final Report/final-report-requirements.md`. Graders assess this repository at the commit
named in the report, so every number in the report must be reproducible here.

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
- **Ground-truth isolation:** the learning loop reads only `ExerciseRecord.public_view()` /
  `events.jsonl`. Never let it read `truth.json`, `configs/faults.yaml` or `GroundTruth`; that
  would be leakage and invalidates the evaluation. `tests/test_island.py` guards part of this.
- **Determinism:** the world engine is plain code and deterministic per seed. LLM calls (planned)
  must be cached by prompt hash so runs can be reproduced.
- **D2 separation:** inquiry text used to design faults or prompts must not be reused as the
  real-text test set.
- Numbers in `configs/island.yaml` are design assumptions; the report must present them as such.
- No secrets in the repo: `.env` is git-ignored; use `.env.example` for keys' names only.
