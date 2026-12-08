# Authentic-text reservoir-review case study

This additive extension was selected after the earlier synthetic/SciFact results.
It preserves the original primary experiment. Source prose is human-authored;
questions, relevance judgments and adjudication are AI-created, without human
annotation validation. This is **one reservoir-safety review**, not response logs
or an independently sampled set of reviewer requests.

## Frozen first run

All 12 queries search the same 177 retained narrative paragraphs. One scope
question was excluded before ranking but remains in inference. The primary metric
uses 11 answerable questions and 12 sufficient query/passage links.

| Method/control | MRR@5 | Hit@5 |
| --- | ---: | ---: |
| BM25 | 0.954545 | 100% |
| Frozen BGE | 0.931818 | 100% |
| Equal-weight full-ranking fusion | 1.000000 | 100% |
| Longest / shortest / longest last | 0.000000 | 0% |
| Source order / opaque ID order | 0.000000 | 0% |
| Causal-word count | 0.002694 | 1.3468% expected |
| Uniform random order | 0.014057 | 3.0758% expected |

Controls average exactly within score ties. Fusion improves only the overflow
capacity question (`q_cc515d5ccbf0e8343f82`): BM25 places support second and BGE
fourth, while fusion puts it first. The relevant paragraph connects the December
1964 spillway damage to the increased capacity requirement; the component winners
concern inspection arrangements. The other ten queries rank support first for all
methods. There is no event-level confidence interval or population-superiority
claim. A curated and relatively easy question set limits this result's reach.

The 11 questions have disjoint sufficient sets. Any single shared query-blind
order therefore has an oracle ceiling H(5)/11 = 0.207576 MRR@5 and 5/11 = 45.4545%
Hit@5. This uses gold knowledge to define a conditional upper bound, not a runnable
baseline. Actual retriever scores exceed it, showing question-sensitive selection
within this packet; neither the bound nor the AI labels prove general causal
understanding or practical usefulness.

Both label sets were frozen before ranking. `metrics-inclusive.json` includes the
disputed bare summary recommendation; all three retriever scores remain equal to
strict scoring. This does not imply all control/null metrics are unchanged.
All 189 encoder inputs fit below 512 tokens (maximum 284), so none was truncated.

## Source, labels and limitations

The [data card](../../data/toddbrook/README.md) records official source links,
Crown/OGL attribution, source-position curation and exclusions. The 177 passages
were fixed before questions. Four initial targets per source-length tertile
balance question authoring; author targets are not automatic gold. Two reviewers
label all 2,124 pairs, then adjudication resolves four disagreements and excludes
the unsupported spillway-specific staff attribution. The bare summary-list item
is handled by strict and inclusive frozen labels. Neither high agreement nor
independent source authorship validates the AI relevance judgments.

The source is one already-published report, with correlated curated questions,
unknown source/model exposure, conservative quoted-material exclusions, and no
human relevance review or measured reviewer benefit. The official investigation
excludes incident response. High performance here does not validate retrieval
from unstructured operational dispatch logs.

## Publication, execution and reproduction

The 33-file freeze is published at `afee6949bf7c0da604b8243d17aa6aef98f5f789`.
`freeze-publication.json` preserves an anonymous pre-run fetch and GitHub CI
metadata. The encoder start is locally recorded in `raw/run-provenance.json`.
All six model/tokenizer files match the pinned hashes; rankers/settings are
unchanged. The source manifest and raw reviews precede inference.

Run replay from a **Git clone checked out at the submitted commit**. The runner
records `git rev-parse HEAD`, so Git metadata is required; a source archive alone
is insufficient. This provenance requirement does not change the saved rankings.

Offline replay with base locked dependencies, without downloading a model:

```bash
PYTHONPATH=src uv run --locked python -m sanad.evaluation.document_case run \
  --public data/toddbrook/prepared/public.json \
  --freeze data/toddbrook/freeze.json \
  --replay results/toddbrook/raw --out runs/toddbrook-replay

PYTHONPATH=src uv run --locked python -m sanad.evaluation.document_case score \
  --public data/toddbrook/prepared/public.json \
  --labels data/toddbrook/labels.json \
  --rankings runs/toddbrook-replay/rankings.json \
  --out runs/toddbrook-replay/metrics.json
```

Use a new output directory. Compare rankings and metrics byte for byte with
`raw/rankings.json` and `metrics.json`. Replace `--replay` with `--model-dir <pinned
checkpoint>` in the frozen NLP environment for encoder inference. A repeat run is
reproduction, not another test. For the inclusive sensitivity, use
`data/toddbrook/labels-inclusive.json` and a fresh score destination.

`verification.json` records byte-identical prepared data, saved-vector replay,
rescoring and an independent raw-ID first-hit join. It is not a second encoder
execution. All source prose, labels and ranking settings remain frozen.
