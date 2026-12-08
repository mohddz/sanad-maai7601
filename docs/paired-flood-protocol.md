# Prospective paired-decision flood audit

This extension is declared after the original flood and SciFact results. It does
not replace their primary endpoint, repair their labels, or claim human validation.
The question is whether unchanged retrievers respond to which documented decision
is asked about when length, request identity and generic causal wording are shared
by support and distractors.

## Collection and annotation, before rankings

- A separate AI author creates four development and 24 test incident windows in
  English flood-response exercises. All 12 authored messages per window enter the
  candidate set; no simulator truth or target-dependent selection is used.
- The four development windows check the construction/export format, not model
  selection. Blinded reviews and reported retrieval metrics concern the test
  packet; no settings are chosen from either new split.
- Each window has two distinct documented decisions about the same request and
  one independently sufficient message for each decision. Both decisions get an
  operational and an equivalent ordinary-language question. This yields 48 test
  decision tasks, 96 test query variants, clustered in 24 independent incidents.
- Same-request notes about other decisions, causal notes for other requests and
  noncausal outcome updates are distractors. Causal language appears in both
  supports and insufficient messages. Short and long supports and distractors are
  intentionally interleaved; a support must not be uniquely longest. Each window
  contains at least one insufficient message as long as either support.
- A passage is sufficient only if it alone identifies the target request, the
  questioned decision/outcome and its documented reason. Neither the question's
  presupposition nor another message supplies a missing outcome or causal link.
- Two separate AI sessions read only the public packet and this rule, label every
  decision-passage pair and check wording equivalence before seeing author labels
  or rankings. A separate adjudicating session resolves disagreements before
  ranking; its prior exposure and model identity are reported. Ambiguous decisions
  and both their query variants are excluded together. No human labels or measured
  annotator reliability are claimed. Agreement is a process check only.
- The author is isolated from existing passages, model output and reviews. This
  remains newly AI-authored controlled data, not independently sourced real logs.

## IDs and freeze

IDs are SHA-256 prefixes of a fixed namespace, incident index and message/query
index, never of relevance labels. The exact conversion is committed. All messages
retain their source order. The public packet, both raw reviews, author intentions,
adjudication, settings, code and environment hashes are frozen and published before
test ranking. The first frozen test run is the reported run; no rewriting or
settings selection follows its results. Development and test use different
incidents and phrasing; the author documents wording families.

## Fixed analysis

Use the original BM25 (k1=1.2, b=0.75), pinned frozen BGE and equal-weight full-list
RRF (k=60). Primary extension endpoint: mean first-support reciprocal rank at five
on ordinary-language questions, comparing RRF with BM25 and BGE, with 10,000 paired
incident-bootstrap draws (seed 7601). Average the two decision tasks within an
incident before bootstrapping. Operational wording is secondary. Report all three
methods, Hit@5, paired wins/losses/ties at decision-task level and clustered intervals.

Controls: longest passage, request-ID overlap, generic causal-cue count, source
order, opaque-ID order and exact uniform random order. For score ties, report exact
expected MRR/Hit under uniform within-tie ordering as the control reference, plus
the deterministic ordering as a diagnostic. Describe the tokenization and fixed
causal cue list before ranking. Also report the fraction of windows where a method
selects the correct distinct support first for **both** decisions; identical top-one
passages for the two questions cannot satisfy this criterion. Give representative
errors selected deterministically by query ID and counts for wrong-decision,
wrong-request and symptom-only top-one errors using pre-ranking author metadata.

This is an additive controlled query-sensitivity test. It cannot establish real
flood-domain transfer, human judgment validity, abstention, or reviewer time saved.

## Analytical check added before inference

For two equally weighted decisions with disjoint support sets, any one shared
question-blind order has mean reciprocal rank at most (1 + 1/2)/2 = 0.75: the two
first supports cannot occupy the same rank. This is an oracle upper bound over all
shared orders, not a usable retrieval baseline. If only one decision in a window
survives adjudication, that window's bound is 1 instead. Report each method's mean
and clustered interval relative to this bound, alongside the predeclared component
comparisons. It is a diagnostic derived from the paired design, not selected by
observing results; all intervals are unadjusted and conditional on this collection.
