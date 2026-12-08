# Blinded authentic-text case-study review

Read the full assigned `review-packet.json`, this guide and the case-study
protocol. Do not open author targets, author rationale, another review, rankings,
metrics or adjudication. The corpus consists of human-authored Crown narrative
from a reservoir-safety investigation. It is not emergency response logs, and its
conclusions can be qualified or counterfactual.

Each question asks for a stated explanation of a named action, outcome or review
conclusion. Label **every** query–passage pair:

- `S`: this one passage independently establishes the queried action/outcome or
  conclusion and its explanation, with the same certainty/attribution as asked.
- `I`: wrong topic/decision, outcome alone, mechanism alone, background overlap, or
  a missing premise that would require reading another paragraph.
- `A`: genuine ambiguity about the question or evidence that changes sufficiency.

The uniform published title identifies the document. It does not supply missing
actors, an outcome, an explanation or an antecedent from another paragraph. Do not
silently turn "might", "likely" or "would have" into an established historical
cause. If a question overstates what the report says, flag its scope rather than
repairing it in your head. Multiple supports and no-support questions are allowed;
do not force the author's intended one-positive design.

## Complete matrix output

Write JSON with `reviewer`, `model`, `public_sha256`, `passage_ids` in the exact
packet order, `queries` and `blinding`. Each query entry has `query_id`, `labels`
(one `S`/`I`/`A` for every passage in that order), `rationales` and `issues`.
Provide a grounded rationale for each `S` and `A` using
`{passage_id,label,rationale}`. Query issues use `{severity,issue}`. Negative labels
still belong in the full matrix; do not omit unselected rows or use a ranked pool.

Record actual configured model/session provenance. Do the review yourself, without
subagents or an advisor. Validate complete unique query coverage and full matrix
width before exclusive-create saving. Preserve that raw file after saving. Do not
compare with author expectations or another reviewer, run retrieval, download a
model, commit, push or send messages outside this task. This is an AI review,
not human annotation or a measured reliability study.
