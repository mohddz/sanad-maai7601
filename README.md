# Sanad: Finding Evidence in Flood Exercise Logs

MAAI7601 Applied Natural Language Processing, MBZUAI. Author: Mohamed Saqer Mohamed Saif Alzaabi.

Sanad helps an after-action reviewer locate passages about a particular request or decision in an English flood exercise record. Given the reviewer's question and the incident's visible logs, it returns up to five citations. The experiment asks whether combining lexical and semantic rankings surfaces sufficient evidence earlier on held-out paraphrased questions.

The island simulator supplies background events. The benchmark adds authored dispatch, handover and field entries that make the mechanism observable. Evidence is judged by the visible text. Private simulator state and relevance labels stay out of the rankers. See the [evidence pilot](docs/evidence-pilot.md) and [benchmark data card](data/benchmark/README.md).

## Interpretation and validity audit

The original comparison is descriptive within a small synthetic benchmark, not evidence of explanation recognition or real-world benefit. A post hoc audit found the designated support uniquely longest in every answerable case; query-blind longest-passage ranking scores MRR@5 = 1.000. Candidate windows were also selected around a simulator-truth target. See the [reproducible audit](results/audit/README.md).

A separate [AI-only exploratory development pilot](results/pilot-ai-only/README.md) uses explicit pair judgments and preserved cross-model reviews. It has four answerable questions, no human validation, and a competitive identifier-only control. It is not a new held-out test. The original data and primary results remain unchanged.

A later [prospective synthetic stress audit](results/prospective-ai-audit/README.md) uses 12 fresh incidents, full public time windows and process-separated AI author/reviewer/adjudicator sessions. Eight answerable base incidents remain after pre-ranking exclusions. Simple ID and opaque-order controls remain competitive; this does not establish semantic superiority or human-validated transfer.

A separate [external evidence-retrieval validation](results/external-scifact/README.md) applies the unchanged methods to the original SciFact development split: all 300 claims against all 5,183 abstracts, scoring the 188 claims with published human evidence annotations. MRR@5 is 0.758 for BM25, 0.832 for BGE and 0.819 for fusion; length and document-order controls are near zero. The data and implementation were frozen publicly before this run. This scientific-document task does not validate flood-domain usefulness, and prior model exposure to this public dataset is not excluded. Source attribution, license notices, full inputs, rankings, embeddings and offline replay are included.

## Paired-decision flood extension

A separately frozen [24-window paired audit](results/paired-flood/README.md) asks two
different decision questions about every complete 12-message window. Blinded AI
reviews precede ranking; no new human validation is claimed. On 48 ordinary-wording
decisions, BM25/BGE/RRF score 0.489/0.492/0.576 MRR@5. Fusion improves both component
means with positive unadjusted incident-bootstrap intervals, but selects both
correct explanations first in only 4/24 windows. Status-only retrieval remains a
major failure; length-only Hit@5 is 96.9%, so recall alone remains unpersuasive.
Original data, settings and results are preserved. See the protocol, raw reviews,
freeze, full controls and saved-vector replay rather than treating this as real
flood-domain validation.

## Authentic-source reservoir-review extension

A [separately frozen authentic-text case study](results/toddbrook/README.md)
searches 177 retained narrative paragraphs from the official Toddbrook Reservoir
review. The human prose was fixed before 12 AI-authored questions. AI reviews and
adjudication retain 11 answerable queries, without human label validation.
BM25/BGE/fusion score 0.955/0.932/1.000 MRR@5, with all support within five citations;
fusion's improvement is confined to one query. Length and source/ID-order controls
score zero. This single reservoir-safety report excludes incident response and
does not establish performance on operational logs or measured reviewer benefit.
Source spans, OGL attribution, raw judgments, both frozen label sets and replay
artifacts are included.

The paired audit also has a newly quantified **post hoc length shortcut**: moving
the uniquely longest insufficient note last gives 0.726 MRR@5 and 99.0% expected
Hit@5. Fusion's 17/24 certified paired support preferences show narrower question-
specific matching, not correct first citations in every case. Original frozen
data and rankings are unchanged; see the paired-results diagnostic section.

## Reproduce the experiment

From the repository root, use Python 3.12 and [uv](https://docs.astral.sh/uv/). The BGE model downloads on first use. Its [revision](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a) is pinned in the code.

```bash
uv run --locked --extra nlp sanad experiment --split dev
uv run --locked --extra nlp sanad experiment --split test
```

Each command builds the benchmark, runs BM25, frozen BGE and equal-weight reciprocal rank fusion, and writes `public.json`, `gold.json`, `rankings.json` and `metrics.json` under `runs/benchmark/<split>/`. The output records the candidate-data digest, settings, dependencies and per-query ranks. To use a local copy of the pinned weights, pass `--model-dir <path>`. The `build-benchmark`, `rank` and `score` commands can also be run individually. The `rank` command takes a public JSON bundle and an output destination. It accepts `--methods bm25` for lexical retrieval without the NLP extra.

The primary metric is MRR@5 for answerable paraphrased questions. Hit@5 and operationally worded questions are secondary. The test includes cases with the supporting passage removed for qualitative inspection of forced ranking. See the data card for the cohort and limits.

## Code and checks

- `src/sanad/benchmark.py` builds the public and gold files from the simulator and authored manifest.
- `src/sanad/public.py` defines and validates the rankers' input.
- `src/sanad/retrieval.py` implements BM25, BGE embeddings and rank fusion.
- `src/sanad/evaluation/retrieval.py` joins saved rankings to labels and scores them.

```bash
uv run --locked pytest -q
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
```

`sanad simulate` still generates debugging records and simulator truth. Use `sanad build-benchmark` for ranking inputs. The original proposal's multilingual agents, broader learning loop and repeated-exercise verification are future work.

The unused proposal learning-loop scaffolding has been removed from the delivered package. See [method choices and interpretation](docs/method-choices.md) for fixed-setting rationales, scope and known benchmark overlap.

## Component analysis and rights

The [post hoc component audit](results/external-scifact/README.md#additional-post-hoc-component-and-budget-analysis) adds paired fusion-versus-BGE uncertainty and an inspection-budget figure from the same saved ranks. No original labels, settings or rankings change. The report distinguishes this known-benchmark implementation check from independent validation of real flood explanations.

Original Sanad code is [MIT licensed](LICENSE). [Third-party notices](NOTICE.md) preserve the separate SciFact claims/abstracts and model terms. The historical optional environment remains compatible with all frozen lockfile hashes; base installation supports BM25 and offline replay.
