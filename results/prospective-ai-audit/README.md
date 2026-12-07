# Prospective AI-only synthetic stress audit

This separately specified audit has 12 fresh AI-authored incidents, 24 paired questions and 163 public records from 187 source records. Public eligibility anchors were selected in the synthetic outlines; every complete source message within the inclusive +/-2-hour window was exported. The structural validator checks exact source-to-public equality and paired-query metadata. It cannot establish that synthetic logs represent real operations or prove the author's internal chronology.

A fresh author received only the protocol, not v1/pilot examples or scores. Separate Codex and Fable sessions received only public records and the strict rule, and completed 326 pair judgments before comparison. Both proposed 24 sufficient pairs; cross-model agreement is not human annotation reliability. A third AI adjudicator, not the author, reviewed all pairs and query issues without author intentions or retrieval outputs. The MN-583 query pair presupposes a requested quantity not established in the explanatory record, so both variants (26 pairs) were marked ambiguous and excluded before retrieval. Final labels: 22 sufficient, 278 insufficient, 26 ambiguous. Three further incidents lack support and are qualitative only.

**Scored sample: eight answerable base incidents, eight operational questions and eight ordinary-language variants.** Variants are correlated, not 16 independent incidents. This is a small AI-only synthetic stress audit, not human validation, real-record evaluation, a new primary hypothesis, or completion of full v2. The source packet was not repaired after reviews or scores.

## Freeze and execution

Protocol commit: `dffb65032e2f4bfc07fd9812d39c87ecb926e469`; packet/window validation commit: `fb3b541`; published adjudication/settings/code freeze: `b3f3f5132545a009e29964987aef930ba50526de`. The freeze was pushed before the first retrieval run. `raw/run-provenance.json` records actual UTC timing, dependencies and the validated freeze hash. The original BM25/BGE/fusion settings were used unchanged. Original v1 and six-incident pilot freezes remain intact.

**Use `stress-metrics.json` for this audit's summaries and controls.** `raw/metrics.json` is retained from the unchanged common pilot runner; its legacy ID-only regex does not recognize hyphenated request IDs. The prospective stress scorer, implemented and frozen before retrieval, replaces that control with an explicitly specified optional-hyphen ID recognizer. All other ranks, scores and exclusions are identical. `raw/rankings.json` contains all three rankers for all 24 questions; missing-support/ambiguous queries are not silently dropped from inference.

| Method/control | Operational MRR@5 | Ordinary-language MRR@5 | Ordinary-language Hit@5 |
| --- | ---: | ---: | ---: |
| BM25 | 0.750 | 0.604 | 7/8 |
| Frozen BGE | 0.771 | 0.640 | 8/8 |
| Rank fusion | 0.854 | 0.656 | 8/8 |
| Longest passage | 0.244 | 0.244 | 4/8 |
| Shortest passage | 0.000 | 0.000 | 0/8 |
| Identifier overlap only | 0.692 | 0.692 | 7/8 |
| Opaque citation order | 0.650 | 0.650 | 6/8 |
| Exact random expectation | 0.219 | 0.219 | 0.461 expected proportion |

The deterministic longest-passage cue no longer perfectly identifies gold, but arbitrary citation order and lexical identifier overlap remain competitive on ordinary-language questions. No shortcut-free reasoning, superiority or transfer claim follows. Do not regenerate records, tune the rankers or select only favorable cases after this run. No intervals are reported for this small AI-only sample.

## Post hoc counted top-one audit

`top-one-audit.json` counts all eligible queries: ordinary-language BM25 ranks support first on 3/8, an insufficient passage mentioning the target ID on 4/8, and an insufficient passage without the target ID on 1/8. BGE and fusion each rank support first on 4/8 and insufficient target-ID passages on 4/8. These structural categories are not a semantic cause taxonomy: they do not distinguish symptoms, wrong causes or wrong requests. The analysis was added after the saved run and does not change labels or scores.

## Reproduce from saved rankings

```bash
uv run --locked python -m sanad.evaluation.collection --folder data/prospective-ai-audit --out runs/collection-check.json
uv run --locked python -m sanad.evaluation.stress --public data/prospective-ai-audit/public.json --labels data/prospective-ai-audit/adjudication.json --rankings results/prospective-ai-audit/raw/rankings.json --metadata data/prospective-ai-audit/collection-metadata.json --out runs/stress-rescored.json
uv run --locked python -m sanad.evaluation.stress_errors --public data/prospective-ai-audit/public.json --labels data/prospective-ai-audit/adjudication.json --rankings results/prospective-ai-audit/raw/rankings.json --metadata data/prospective-ai-audit/collection-metadata.json --out runs/stress-errors.json
```

Create `runs/` first. Full inference reproduction requires the locked NLP extra and an explicit local copy of the original pinned BGE checkpoint:

```bash
uv sync --locked --extra nlp
uv run --locked python -m sanad.evaluation.pilot_run --public data/prospective-ai-audit/public.json --labels data/prospective-ai-audit/adjudication.json --freeze data/prospective-ai-audit/freeze.json --model-dir /path/to/pinned/checkpoint --out runs/stress-reproduction/raw
```

Then run the stress scorer on `runs/stress-reproduction/raw/rankings.json`. The output folder must be new. No parameter selection is allowed. The runner validates every frozen file before model construction; accompanying source/metadata never enters the ranker. The strict labels are AI judgments; independent human validation was unavailable.

## Post hoc tie-break interpretation

`id-tie-audit.json` holds identifier scores fixed and calculates the exact expected first-sufficient rank under uniform ordering within each score tie. Ordinary-language expected MRR@5 is 0.274678 and expected Hit@5 is 0.573864, compared with the frozen deterministic ID-control values 0.691667 and 0.875. Opaque citation order puts support first on five of eight incidents. The two controls therefore share a favourable tie-break and are not independent shortcut findings. Neither original deterministic row is changed.

`data/prospective-ai-audit/id-provenance.json` records the author's subsequent account: IDs came from truncated `uuid.uuid4()` calls without label inputs, after prose and intentions were written. A seeded RNG shuffled the completed cases/queries, not IDs. No generator script or entropy state was saved; the account is self-attested. The favourable ordering remains unexplained. No anomaly probability, selection allegation or confirmatory randomness claim is asserted. IDs must not be regenerated after seeing this diagnostic.

Reproduce without retrieval:

```bash
uv run --locked python -m sanad.evaluation.tie_audit --public data/prospective-ai-audit/public.json --labels data/prospective-ai-audit/adjudication.json --rankings results/prospective-ai-audit/raw/rankings.json --metadata data/prospective-ai-audit/collection-metadata.json --out runs/id-ties.json
```
