# Post hoc benchmark validity audit

These controls were added after inspecting the original held-out results. They are descriptive diagnostics, not preregistered primary comparisons. The frozen benchmark and original results are unchanged.

From the repository root, rebuild the original bundles and reproduce the diagnostics without downloading model weights:

```bash
uv run --locked sanad build-benchmark --out runs/audit-benchmark
uv run --locked python -m sanad.evaluation.diagnostics --public runs/audit-benchmark/dev/public.json --gold runs/audit-benchmark/dev/gold.json --out runs/audit-benchmark/dev/diagnostics.json
uv run --locked python -m sanad.evaluation.diagnostics --public runs/audit-benchmark/test/public.json --gold runs/audit-benchmark/test/gold.json --out runs/audit-benchmark/test/diagnostics.json
```

If a local editable installation is not discovered, prefix these commands with `PYTHONPATH=src`. A clean-install check is recorded separately.

The designated sufficient passage is uniquely longest in all 12 development and 24 answerable test cases. Descending token length therefore gives MRR@5 = 1.0 for both question forms. Uniform random first-hit expectations are calculated exactly, including the multiple-support case, rather than estimated by Monte Carlo. Test random expectation is MRR@5 = 0.085652 and Hit@5 = 0.187559. Removed-evidence cases are excluded from answerable metrics.

This cue limits what retrieval success establishes. Equal inputs make the original method comparison controlled, but the data do not establish that any method recognizes explanations independent of authoring style. Candidate collections were also prepared around a truth-selected affected dispatch and prioritized same-request mentions; this is not end-to-end retrieval across an entire exercise.

`dev-summary.json` preserves the existing development aggregate metrics. Its public digest must match `dev-diagnostics.json`; its values are not a new ranking run. Development paraphrase MRR@5 was 0.708 BM25, 0.347 BGE, 0.489 fusion. All methods scored higher on paraphrased questions than operational questions in both splits. Paraphrases were not demonstrably a harder lexical condition.

The incident-level bootstrap is conditional on a small set of authored styles. Its uncertainty does not cover transfer to independent authors, corpora or annotation practices. Human validation is pending; prospective v2 materials must not be described as an evaluated dataset.

## Post hoc BM25 normalization sensitivity

`sensitivity.py` reuses the original BM25 implementation, keeping k1, IDF, tokenization and tie-breaking fixed. It separately compares the original b=0.75 to b=0 (constant normalization k1), without editing or replacing the frozen ranker/settings/results. On test paraphrases, MRR@5 changes from 0.651 to 0.826; operational MRR@5 changes from 0.510 to 0.771. This supports the concern that passage length affects the original comparison. It is an exploratory sensitivity, not validation of explanation recognition or a development-selected improvement. No fusion or BGE rerun was selected to exploit this result.

```bash
uv run --locked python -m sanad.evaluation.sensitivity --public runs/benchmark/test/public.json --gold runs/benchmark/test/gold.json --out runs/benchmark/test/sensitivity.json
```

Development and test aggregates are saved separately. The original b=0.75 rows reproduce the saved BM25 summaries; all primary results remain unchanged.
