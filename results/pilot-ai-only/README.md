# AI-only exploratory development pilot

Six AI-authored incidents, six questions and 48 passage judgments. Under the explicit strict evidence rule, four questions are answerable (five sufficient passages in total), two have no sufficient passage and none is excluded for ambiguity. All labels, source, controls, settings and scorer code were frozen in commit `d8fa0e0d31866572f36ca365b4361174ed1c3dab` before the first pilot ranking. See `data/benchmark-v2/pilot-freeze.json` and the measured UTC run timestamps in `run-provenance.json`.

This is not a held-out test, human validation, full v2 benchmark or estimate of generalization. Original v1 data, rankers and primary results are unchanged. Codex and Fable reviewed the packet before retrieval; adjudication was performed by the AI author, whose prior authorship is disclosed. One original positive became insufficient because it did not itself state the outcome. Raw AI reviews are preserved byte for byte (CSV CRLF is intentional provenance).

| Method/control | MRR@5 | Hit@5 |
| --- | ---: | ---: |
| BM25 | 0.625 | 4/4 |
| Frozen BGE | 0.750 | 4/4 |
| Rank fusion | 0.667 | 4/4 |
| Longest passage | 0.250 | 1/4 |
| Shortest passage | 0.333 | 4/4 |
| Operational identifier overlap | 0.688 | 4/4 |
| Opaque citation order | 0.438 | 3/4 |
| Exact uniform random expectation | 0.333 | 0.692 expected proportion |

All denominators are the same four answerable questions. Random expectations account for two sufficient alternatives in one question. No confidence interval or superiority claim is made. ID-only matching remains strong; eight-record collections and multiple alternatives make chance Hit@5 high. The pilot addresses the deterministic longest-passage cue but does not establish shortcut-free explanation recognition. Do not tune or reauthor this packet based on these results.

## Reproduce scoring without model inference

```bash
uv run --locked python -m sanad.evaluation.pilot --public data/benchmark-v2/pilot-public.json --labels data/benchmark-v2/pilot-adjudication.json --rankings results/pilot-ai-only/rankings.json --out runs/pilot-rescored.json
```

Create `runs/` first if absent. For a complete rerun, install the locked NLP extra and obtain the original pinned checkpoint through the original reproduction recipe. Supply its local path explicitly (the runner will not download a model):

```bash
uv sync --locked --extra nlp
uv run --locked python -m sanad.evaluation.pilot_run --public data/benchmark-v2/pilot-public.json --labels data/benchmark-v2/pilot-adjudication.json --freeze data/benchmark-v2/pilot-freeze.json --model-dir /path/to/pinned/checkpoint --out runs/pilot-reproduction
```

The output folder must not contain previous artifacts. The runner checks every frozen file and unchanged settings before loading BGE and records actual runtime versions and times. Reproduction after publication is allowed; no result-dependent model selection is permitted. Some platforms can change floating-point scores; compare ranked citations and metrics and report any difference. This run used Python 3.12.11 with the exact dependencies in the saved provenance. An explicit `PYTHONPATH=src` prefix works around this machine's intermittent editable-package hidden-file issue.

## Review artifact availability and identifier-control limits

The historical review records mention `runs/review/pilot-agent-review.csv` and `runs/review/pilot-fable-independent.csv`. Their byte-identical published copies are `data/benchmark-v2/ai-reviews/codex-original.csv` and `fable-independent.csv`; provenance hashes identify the same bytes. The provisional AI-author expectations are now published as `data/benchmark-v2/pilot-author-labels.json`, preserving their original non-gold status. Final adjudicated labels remain separate and frozen.

Every sufficient pilot passage names the target operational identifier. Each answerable query has only four or five ID-matching candidates, so the ID-only rule guarantees Hit@5 on these four questions. Its reciprocal-rank value additionally depends on opaque-ID tie-breaking; it is not a semantic baseline or evidence that relevance ordering has been learned. A reviewer also noticed a target-ID-plus-causal-word cue after seeing this tiny packet and its labels; this is a fitted post hoc observation, not an independently validated rule.
