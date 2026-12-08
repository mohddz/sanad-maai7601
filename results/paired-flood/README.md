# Prospective paired-decision flood results

This is an additive controlled audit after the original flood/SciFact experiments.
It does not replace the original primary result or claim human flood validation.
The [protocol](../../docs/paired-flood-protocol.md), [data card](../../data/paired-flood/README.md),
raw AI reviews and [adjudication](../../data/paired-flood/adjudication-provenance.json)
explain construction, scope decisions and process limitations.

## First frozen run

The 24 test windows contain all 288 source messages. Each has two distinct decision
questions and two wording variants: 48 decision tasks, 96 queries. Both reviewers
covered all 576 decision/passage pairs. All decisions retained one sufficient
passage; no performance-based exclusion or retuning occurred.

| Method/control | Ordinary MRR@5 | Ordinary Hit@5 | Both decisions first, out of 24 |
| --- | ---: | ---: | ---: |
| BM25 | 0.489 | 70.8% | 2 |
| Frozen BGE | 0.492 | 85.4% | 2 |
| Equal-weight RRF | 0.576 | 87.5% | 4 |
| Longest passage | 0.400 | 96.9% expected | 0 |
| Request-ID overlap | 0.285 | 62.5% expected | 0 |
| Generic causal words | 0.254 | 55.6% expected | 0 |
| Source order | 0.166 | 37.5% | 0 |
| Opaque ID order | 0.234 | 41.7% | 0 |
| Uniform random | 0.190 | 41.7% expected | 0 |

Control MRR/Hit use exact uniform expectation within score ties. A common order is
shared across both questions in a window, so it cannot put both disjoint supports
first. Deterministic control tie scores are retained separately in `metrics.json`.

On ordinary wording, RRF minus BM25 is **+0.086** (95% incident-bootstrap interval
**[+0.022, +0.146]**, 19 wins/4 losses/25 ties at decision level). RRF minus BGE is
**+0.084 [+0.005, +0.164]**, 15 wins/9 losses/24 ties. The estimator first averages
two decision differences within an incident, then resamples the 24 incidents
10,000 times with seed 7601. These are unadjusted, conditional intervals, not
evidence about independent authors or real operational records.

Operational MRR@5 is 0.500 BM25, 0.464 BGE and 0.551 RRF. Operational RRF minus
BM25 is +0.051 [-0.053, +0.153], and minus BGE +0.088 [+0.008, +0.169]. Both-first
resolution is 2/24, 3/24 and 3/24 respectively. Wordings are correlated variants.

## What improves, and what still fails

The original uniquely-longest gold shortcut no longer solves these decisions.
Generic causal-word and ID controls are weak. Fusion improves early ranking on
this constructed ordinary-wording test, but often retrieves the right status
without its reason. Of 48 ordinary queries, its 29 top-one errors comprise 16
status-only notes, 11 other-decision causes and two other-request causes. These
error categories are authored metadata; the insufficiency labels were separately
AI-reviewed. The [first-support figure](figures/first-support-ranks.png) shows all
48 outcomes, including the six fusion top-five misses.

The deterministic example rule chooses the smallest failing query ID. For
`q_0f1e9eff799a9c8a2ffd` (ROAD-146 reopening), fusion ranks the status “survey required
before reopening” first, while the message explaining the need for a passing
load-bearing survey ranks second. All 384 encoder inputs fit within 59 model
tokens, so truncation cannot explain these paired-audit misses.

High Hit@5 alone remains weak evidence: length ranking reaches 96.9% expected
recall because it often includes both supports within five notes. Also, any shared
question-blind order has an **oracle upper bound** of (1 + 1/2)/2 = **0.750** mean
MRR, since the two disjoint supports cannot both occupy rank one. No method
exceeds this ceiling. Fusion minus it is -0.174 [-0.286, -0.065]. The oracle uses
gold to define a bound, is not a deployable baseline, and does not imply a known
blind method achieves it. The 4/24 correct paired top-one outcomes demonstrate
limited question sensitivity, not robust explanation recognition.

## Post hoc residual-length and support-preference diagnostics

Independent release review found a surviving shortcut: the uniquely longest note
is insufficient for both questions in all 24 windows. Move it last, then rank the
rest by decreasing token count. Exact within-tie expectation reaches **0.725521
MRR@5 and 98.9583% Hit@5**, above all retrievers. This rule was discovered after
results and is not an independently validated method. It cannot reverse support
preferences between the two questions.

A separate post hoc diagnostic asks whether each question's known support ranks
before the other decision's support, in both directions. Ordinary-wording counts
(certified / failed / unresolved) are BM25 **6/12/6**, BGE **15/7/2**, fusion
**17/6/1**, out of 24 windows. If both notes are absent from the saved top five,
that comparison is unresolved; unresolved cases are retained in the denominator.
These compare known supports, not accuracy against every distractor. Fusion still
puts both sufficient passages first in only 4/24 windows. A common question-blind
order cannot pass both preferences. The result establishes limited question-
specific selection, while the length control and status-only winners prevent a
claim of robust explanation recognition. See `posthoc-diagnostics.json` and
`src/sanad/evaluation/paired_diagnostics.py` (toy-fixture tests only).

## Freeze, runtime and reproduction

The 31-file freeze was published at
`33de5b23145d9dfc44d8b84c819d55180d9ff96c`. Its GitHub CI was created at
07:42:18 UTC, before the recorded inference start at 07:42:41 UTC. An anonymous
fetch also verified the frozen bytes before local inference. See
`freeze-publication.json` and `raw/run-provenance.json`; the inference start is a
locally recorded timestamp. All six cached model/tokenizer hashes were verified.
Settings and original ranker source remain unchanged.

Run replay from a **Git clone checked out at the submitted commit**. The runner
records `git rev-parse HEAD`, so Git metadata is required; a source archive alone
is insufficient. This provenance requirement does not change the saved rankings.

With base dependencies, replay without downloading or loading a model:

```bash
PYTHONPATH=src uv run --locked python scripts/run_paired_flood.py \
  --public data/paired-flood/public-test.json \
  --freeze data/paired-flood/freeze.json \
  --replay results/paired-flood/raw --out runs/paired-replay

PYTHONPATH=src uv run --locked python -m sanad.evaluation.paired_flood score \
  --public data/paired-flood/public-test.json \
  --packet data/paired-flood/review-test.json \
  --adjudication data/paired-flood/adjudication-test.json \
  --rankings runs/paired-replay/rankings.json \
  --author-key data/paired-flood/author-key.json \
  --out runs/paired-replay/metrics.json
```

The output directory must be new. Compare replay rankings and metrics byte for
byte with `raw/rankings.json` and `metrics.json`. For new encoder execution, install
the frozen NLP environment and replace `--replay` with `--model-dir` naming the
pinned cached checkpoint. A repeat run verifies reproducibility, not another test.

`verification.json` records a byte-identical source conversion, vector ranking
replay and rescore, plus an independent raw-ID first-hit join. Raw vectors and
their exact text order are retained. The new audit remains one-author synthetic,
AI-judged, deliberately structured data; no human reliability, abstention quality,
real flood transfer or reviewer-time benefit follows.

The verification record can be regenerated with `scripts/verify_paired_flood.py`
after rebuilding and replaying, passing `--rebuilt`, `--replay`, `--model-dir`
(the cached tokenizer only) and a new `--out` path. The figure is generated by
`scripts/plot_paired_flood.py` with Matplotlib 3.10.0 and Times New Roman; plotting
dependencies are separate from the frozen experiment environment.
