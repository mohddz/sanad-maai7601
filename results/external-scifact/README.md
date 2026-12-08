# External evidence retrieval: original SciFact development split

This is a separately specified external validation, not a replacement for the
flood-log primary experiment and not the official BEIR test evaluation.

## Fixed evaluation and result

All 300 unchanged claims rank all 5,183 title-plus-abstract documents using the
original Sanad BM25, pinned frozen BGE and full-list reciprocal rank fusion.
The published SUPPORT/CONTRADICT evidence annotations identify 188 score-eligible
claims and 209 relevant claim-document links. The other 112 claims remain in the
rankings but do not enter retrieval metrics. Relevance is taken from `evidence`,
not from `cited_doc_ids`. No new labels, training or tuning were performed.

| Method/control | MRR@5 | Hit@5 |
| --- | ---: | ---: |
| BM25 | 0.758245 | 164/188 |
| Frozen BGE | 0.832092 | 171/188 |
| Rank fusion | 0.819149 | 170/188 |
| Descending token length | 0.003546 | 2/188 |
| Ascending source document ID | 0.000000 | 0/188 |
| Uniform-random expectation | 0.000490 | 0.001072 expected proportion |

Fusion minus BM25 is **+0.060904 MRR@5**, with a conditional 95% query-bootstrap
percentile interval **[+0.026418, +0.097784]**: 34 wins, 12 losses and 142 ties.
BGE minus BM25 is **+0.073848**, interval **[+0.021806, +0.129701]**: 37 wins,
23 losses and 128 ties. Both use 10,000 resamples and seed 7601. Related claims,
fixed corpus composition and incomplete annotation limit those intervals.

BGE has the highest observed score here. The original authored-log length cue is
not reproduced by the specified length control on this collection. These results
show that the same retrievers can find externally annotated evidence in a full
collection; they do not establish an ordering on real flood records or prove
explanation-sensitive retrieval in the original synthetic benchmark.

## Source and freeze chronology

See the [source data card](../../data/external-scifact/README.md) and
[pre-results protocol](../../docs/external-scifact-protocol.md).
Freeze commit: **`915b1427fdd7b20cc8f3138eee0f7eef9184a181`**.
It contains the data, eligibility, adapter, all ranker settings and hashes of the
six model/tokenizer files before inference. The public freeze URL returned HTTP
200 before the runner was invoked; its PR CI check also passed. The run began at
04:49:34 UTC and completed at 04:51:45 UTC on 8 December 2026 (131 seconds).
The runner validated the freeze before loading the model and opened labels for
scoring only after persisting all 900 query-method rankings.

This is a post hoc project extension with a prospectively fixed external run.
The public SciFact data predate BGE, and prior model exposure cannot be excluded.
Do not describe the result as an uncontaminated unseen-to-model test. It also uses
document-level evidence in scientific literature, not single-message sufficiency
for emergency decisions. Human annotation belongs to the SciFact dataset authors;
no human reviewed Sanad's flood labels.

## Artifacts and verification

- `rankings.json`: all 300 claims x three methods x five citations and scores.
- `metrics.json`: all per-query scores, exclusions, aggregate controls and contrasts.
- `embeddings.npz` and `embedding-input-digest.txt`: ordered vectors for complete
  offline recomputation of component rankings and fusion, without loading BGE.
- `run-provenance.json`: freeze commit, input/output hashes, dependencies and times.
- `verification.json`: independent rescoring directly from original source evidence
  keys, exact conversion/replay comparisons and top-one/miss counts.
- `examples.json`: post hoc descriptive examples chosen by the lowest numeric
  claim ID in each category: fusion improvement (48), fusion loss (295), and all
  three missing annotated evidence (239). These did not change any labels/settings.
- `input-audit.json`: descriptive tokenizer coverage, not another performance test.
  455 corpus documents exceed 512 model tokens. Truncation does not necessarily
  remove their rationale. This is an inference limitation, not a scored exclusion.
- `freeze-publication-check.json`: the parent's recorded anonymous pre-run check.

Independent source scoring recovered 129/188 first-ranked evidence hits for BM25,
146/188 for BGE and 142/188 for fusion. There are respectively 24, 17 and 18 misses
in the top five. All three miss eight claims, including claim 239: it links cellular
aging to appearance, but BGE/fusion put *The Hallmarks of Aging* first and omit the
annotated perceived-age cohort study from their five citations. This describes
agreement with the source judgments, not an independent biomedical assessment.

The prepared public/labels/counts files rebuild byte for byte from `source/`.
Full offline rank replay and metrics are byte-identical to the saved artifacts.
The clean freeze checkout passes 116 tests and Ruff. The original flood rankers,
data and primary results remain unchanged.

## Reproduce

The [data card](../../data/external-scifact/README.md#reproduce) provides preparation,
frozen model inference and offline replay/rescoring commands. Substitute the exact
freeze commit above for `FREEZE_COMMIT`. The published scores use the same
MRR@5/Hit@5 five-document budget as Sanad; they are not comparable to a BEIR
leaderboard that uses another split, relevance definition, tokenizer or cutoff.

Attribution and source-specific CC BY 4.0 / ODC-By 1.0 license notices are preserved
with the data. Cite Wadden et al., *Fact or Fiction: Verifying Scientific Claims*,
EMNLP 2020: https://aclanthology.org/2020.emnlp-main.609/.
