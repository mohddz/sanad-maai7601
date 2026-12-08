# External evidence-retrieval validation: pre-results protocol

Drafted 8 December 2026 before downloading the dataset; finalized and published
before retrieval. This is a post hoc extension of the project, with prospectively
fixed settings for this external run.
This supplements the frozen flood-log experiment; it does not replace its primary
comparison, repair its labels, or establish performance on real emergency records.

## Question and scope

Do the same fixed lexical, semantic and fusion implementations retrieve externally
annotated evidence from a complete collection, without a truth-selected local window?
Use the original SciFact development split: all 300 claims against 5,183
scientific abstracts. Score retrieval only on claims with annotated evidence
(expected 188); retain the remaining claims as a separate unscored no-evidence
group. This is not the official BEIR test evaluation. The source task is scientific
claim evidence retrieval, not explaining
an operational decision. A relevant abstract may support or refute the claim and
may require multiple sentences. Do not equate its relevance labels with Sanad's
single-message sufficiency rule.

## Source, selection and separation

- Download the original archive linked by SciFact's `script/download-data.sh`:
  https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz.
  Record SHA256 of the archive, `data/corpus.jsonl` and `data/claims_dev.jsonl`.
- Rank every claim in `claims_dev.jsonl`, without sampling, wording changes or
  exclusions, against every corpus document. Join title and abstract sentences
  with one space. Preserve original IDs.
- Scoring uses only the keys of the original `evidence` mapping with nonempty
  SUPPORT/CONTRADICT rationales. Never use `cited_doc_ids` as evidence labels.
  Include all annotated evidence documents per claim. Claims with empty evidence
  are excluded from MRR/Hit denominators before rankings are inspected; they are
  not forced positives, ranking failures, or an abstention evaluation.
- Do not use the training queries, training qrels or published performance to
  select methods or settings. The settings are inherited from the original Sanad
  experiment. No task adaptation or tuning will be performed.
- Ranking accepts only public text and IDs. Scoring joins the source qrels after
  the rankings are saved. Freeze the prepared public data, labels, source manifest,
  protocol and implementation hashes in a public commit before inference.
- This is a public benchmark that predates BGE. Training contamination and prior
  benchmark-driven model selection cannot be ruled out. Describe it as an external
  validation with no project-specific training, not an uncontaminated held-out test.

## Fixed methods and outcomes

Reuse `rank_bundle`, `BM25`, `BGE`, and full-list reciprocal rank fusion without
modifying their implementations. BM25 k1=1.2, b=0.75; the existing tokenizer;
BGE-small-en-v1.5 pinned revision, query instruction, normalized CLS vector,
512-token truncation and batch 32; fusion k=60, equal weights; ties by ID ascending.
All methods rank the same 5,183 documents. Save each query's five citations/scores.

Report MRR@5 and Hit@5 for all evidence-positive development claims, using
every original annotated evidence abstract as relevant. Report fusion-minus-BM25
and BGE-minus-BM25 paired percentile bootstrap
95% intervals, 10,000 query resamples, seed 7601. Query resampling does not account
for dependencies among claims or incomplete annotation. Include per-query values
and win/loss/tie counts. Do not interpret an interval crossing zero as equivalence.

Before seeing results, specify the controls: descending lexical token length,
ascending document-ID order, and the exact uniform-random first-relevant-rank
expectation with each query's number of relevant documents. These controls ignore
query text. Their aim is to detect the shortcuts seen in the authored flood cases.
Report performance whether positive or negative. No alternative method, parameter,
subset or new dataset will be selected in response to this result.

## Quality, attribution and limitations

SciFact's claims and evidence judgments originate from external human annotation;
we perform no new annotation. Verify IDs, positive labels, counts, archive checksum
and complete joins. Record the pinned model files, package versions, timestamps,
input digests, pre-run commit and elapsed inference time. Evaluate scoring and
conversion on toy fixtures before the real run. Use saved citations for an audit
of representative outcomes after scoring, without changing labels or reranking.

The corpus is research abstracts, the queries are scientific claims, and the
judgments are not exhaustive across all possible evidence. This tests application
of the retrieval pipeline beyond authored logs; it does not measure flood-domain
transfer, human time savings, truthfulness of answers, or operational deployment.

Sources: [SciFact paper](https://aclanthology.org/2020.emnlp-main.609/),
[original data and license](https://github.com/allenai/scifact),
[BEIR conversion](https://github.com/beir-cellar/beir).
Original claims/annotations: CC BY 4.0; corpus abstracts: ODC-By 1.0, per the
original repository's LICENSE.md. Preserve attribution; the BEIR mirror's broad
license metadata is not a substitute for these source-specific terms.

## Pre-download source clarification

The initial draft considered BEIR's 300-query conversion. Source documentation
showed that a citation does not necessarily contain evidence. Before any dataset
download or ranking, this protocol was revised to use original SciFact evidence
annotations and to exclude NOINFO claims only from quantitative retrieval scoring.
No dataset outputs or scores informed this decision.

The ranking artifact retains the existing five-citation budget. To enable offline
recomputation of complete component rankings and fusion without rerunning the
encoder, publish the ordered embedding matrix and its input-text digest. No
additional cutoff or metric is selected after the results are known.
