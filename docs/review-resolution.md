# Final review resolution

The updates below add explanation, diagnostics and package cleanup. They do not
rewrite frozen labels, change ranker settings or replace the original results.

| Review concern | Resolution and evidence |
| --- | --- |
| BM25/BGE/fusion settings lack reasons | Main-report Methods and [method choices](method-choices.md) explain conventional BM25 reference values, a CPU-friendly frozen encoder and the literature RRF constant. No claim of optimized settings is made. |
| Unfavorable development result is buried | Main-report Section 4.2 reports development alongside the primary comparison and explains that weights stayed fixed. |
| External fusion is compared only with BM25 | [Component audit](../results/external-scifact/component-audit.json) adds fusion minus BGE: -0.013, conditional 95% interval [-0.051, +0.023], 18 wins/15 losses/155 ties. This is explicitly post hoc, not a new primary hypothesis. |
| A lower point estimate is treated as a universal ordering | The conclusion is scoped to the primary flood paraphrases and SciFact and states that no clear gain over the stronger component was established. Secondary operational wording remains in Table 1. |
| Thin external error analysis | The audit lists every first-hit position, shared miss and recovered/lost query, and Appendix B adds all component contrasts and a [budget figure](../results/external-scifact/figures/inspection-budget.png). The equal-cost diagnostic is not called human time savings. |
| Public-model benchmark overlap is vague | [Overlap check](../results/external-scifact/benchmark-overlap.json) verifies all 300 claim texts and all 5,183 corpus IDs against BEIR, with corpus text matching after whitespace normalization. The pinned BGE card reports MTEB SciFact. The report calls this a known-benchmark implementation check. |
| Encoder execution was checked only through saved embeddings | [Repeat verification](../results/external-scifact/encoder-verification.json) records a second pinned encoder execution: all embedding values equal exactly and rankings/metrics are byte-identical. |
| Unimplemented proposal scaffolding remains | The unused learning-loop modules and output-only schema types are removed. Simulator behavior and the frozen retrieval boundary are preserved. |
| Missing own-code license | The author selected [MIT](../LICENSE); [third-party notices](../NOTICE.md) preserve separate dataset and model rights. |
| Unused historical optional dependencies | The stale comment is corrected and compatibility is explicit. The published lockfile remains unchanged because all four freezes hash it. Base installation supports BM25 and offline replay; only Torch/Transformers implement encoder inference. |
| Caption/units/heading clarity | Captions have separation from table rules, Hit@5 is expressed consistently as percentages, headings stay with their following text, and the main report remains within four pages. |

## Research limitations that remain open

The primary flood data still have the perfect length shortcut and a truth-selected
window. An honest report cannot retrospectively remove that weakness while
preserving its original experiment. The scientific result is the diagnosis, not a
claim that the benchmark now proves causal evidence recognition.

No new human reviewer was available. A [check of public disaster datasets](disaster-data-suitability.md)
did not identify a verified replacement with independent causal-log evidence
judgments. Neither another AI-authored packet nor a different task is represented
as resolving this requirement. Independently judged emergency records and an
actual reviewer study remain future research.

## Subsequent paired-decision extension

A separate public protocol now specifies an AI-authored paired-decision flood audit.
It is an additive controlled test, not a replacement for the original primary
benchmark or independent real records. Its judgments and results must be frozen
and reported even if they disfavor fusion. Legacy API-key configuration and unused
proposal outcome-scoring helpers are removed. The original CLI is retained byte
for byte because its checksum belongs to the original freeze; its help commands
list the actual retrieval entry points despite its historical module docstring.

The paired-decision run is now frozen and complete. It supplies a more relevant
controlled comparison and counted status/decision errors, while retaining the
original negative result. The lack of independent human judgments and real
records remains explicit. It is not claimed to remove those research limitations.
