# Authentic-text reservoir review case study

This additive case study was selected after the synthetic flood/SciFact results
and the paired-audit review. It addresses source authenticity, not missing human
annotation. It does not replace earlier endpoints or claim held-out-event transfer.

## Source and scope, before questions or ranking

Use the Crown-authored narrative in Professor David Balmforth's *Toddbrook
Reservoir Independent Review Report*, 10 February 2020, published by Defra on
16 March 2020. The source PDF SHA-256 is
`670ffe77eddf5c6ba4198a0b92e865f93244270391faf256486c8d3b0909e594`.
Official publication: https://www.gov.uk/government/publications/toddbrook-reservoir-incident-2019-independent-review

The source explicitly licenses information under OGL v3.0. Redistribute only
eligible report-authored narrative, with attribution, page/bounding-box provenance
and licence text. Do not redistribute the full PDF, figures, tables, logos,
identified third-party content or reproduced inspection quotations. Original PDF
and licence links permit source verification. The report investigates reservoir
design, operation, inspection and maintenance; its terms exclude incident response.
Call this a reservoir-safety review case study, not operational response logs.

Extract all eligible narrative from printed pages 1–50 (PDF pages 5–54), before
authoring questions. Preserve text wording; normalize layout whitespace only.
Remove headers/footers, non-prose captions/tables, footnotes and reproduced quotes
with a documented rule and exclusion manifest. Merge cross-page continuations
before eligibility checks. Split paragraphs exceeding 240 whitespace words at
sentence boundaries; no query/gold-dependent boundaries. Stable IDs derive from
source hash and original page/block spans, not labels or contents selected as gold.
Public passages prepend the same published report title to each verbatim paragraph.
This identifies the document, not a missing action or reason; reviewers must not
import other paragraphs' premises to resolve evidence.

## Questions and judgments

After the corpus is fixed, an AI author proposes 12 questions whose single-passage
supports explicitly state a documented decision/outcome and reason. Select four
initial targets in each corpus length tertile to avoid selecting only long notes.
These are author targets, not final gold. Questions must preserve the report's
uncertainty, attribution and counterfactual qualifications; do not turn a possible
explanation into a proven cause. Do not ask about excluded emergency response.

Two separate AI sessions read the full eligible corpus and questions, label every
query–passage pair and identify multiple, absent or ambiguous supports before
ranking. Use a complete label matrix, with rationales for sufficient/ambiguous
labels and query-scope issues. A passage must independently identify the queried
decision/outcome and its stated explanation. No cross-paragraph joining or premise
borrowed from the question. Adjudication and any exclusions precede the first run.
All source text is human-authored; questions, relevance judgments and adjudication
are AI-created. No human reliability or human qrels are claimed.

## Freeze and fixed analysis

Publish corpus, questions, raw reviews, adjudication, conversion/scoring code,
settings, environment and model/tokenizer hashes before inference. Use unchanged
BM25 (k1=1.2,b=0.75), pinned BGE and equal-weight full-list RRF(k=60), top five.
All questions search the entire eligible corpus. Labels are joined only by the
scorer. Retain first-run rankings/vectors for replay. No method selection or
parameter tuning follows results.

Report MRR@5 and Hit@5 over answerable questions, actual denominator, individual
first hits and paired method wins/losses/ties. Baselines: longest, shortest,
longest-last (maximum-length tier last), causal-cue count, source order, opaque-ID
order and exact uniform random expectation, with exact within-score-tie averaging.
The fixed causal cues match the preceding paired-audit protocol. Report all planned
controls even if they outperform retrievers. Check input truncation and include
an example selected by smallest query ID with a method failure.

This is **one investigation/event**. Queries are correlated, so no event-level
bootstrap interval or broad real-world generalization claim is justified. Give
descriptive within-case results and label/source limitations. Source/model
pretraining exposure is unknown, despite newly authored questions. Human source
authorship does not validate the AI relevance judgments or measure reviewer time.

## Adjudication supplement, fixed before first inference

The two blinded matrices cover all 2,124 pairs and disagree on four. One question
is excluded before ranking: it attributes urgency judgments specifically to
spillway measures, while its staff-account passage discusses MIOS collectively.
The primary denominator is therefore 11 questions with 12 sufficient links.
All 12 questions remain in inference. No question or source paragraph is rewritten.

A repeated recommendation-list item has a genuinely looser reading than the
explicit recommendation paragraph. Primary labels require the explicit
recommendation framing and omit this item. A second label file, frozen at the
same time, adds that item as sufficient for a sensitivity analysis. Both use the
same rankings and 11-question denominator; results will be reported regardless of
whether this changes any score. No post-result choice of relevance set is allowed.

If the eligible questions have pairwise-disjoint support sets, report the exact
shared-order upper bounds: MRR@5 <= H[min(5,n)]/n and Hit@5 <= min(5,n)/n, where n
is the answerable-question count. At most one new question can receive its first
support at each rank. This is a gold-aware mathematical bound over one common
question-blind ranking, not a runnable baseline or a population claim. If supports
overlap across questions, do not apply this bound. The check is added before the
first authentic-case inference, after label adjudication and before any scores.
