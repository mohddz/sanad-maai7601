# Human annotation guide: v2 design and development pilot

**Status: prospective; no human review completed.** The six-incident packet here is an AI-authored synthetic **development-only pilot**, not a held-out test or a completed v2 benchmark. It exercises the evidence rule and review process. It does not satisfy the independent-human authoring or public-window collection gates in [the protocol](../../docs/benchmark-v2-protocol.md). Do not run rankers and select examples from their output.

## Blinded pilot packet

Give a reviewer only this guide, `pilot-public.json` and `pilot-review.csv`. The public JSON contains six cases, one question per case and eight passages per case (48 passages total). Each case has a named target request. Messages range from 15 to 45 whitespace-delimited tokens; opaque citations and passage order were assigned independently of proposed labels. These broad length bounds do not demonstrate successful removal of length/style shortcuts.

**Withhold `pilot-author-labels.json` until the reviewer has submitted their judgments.** That file contains AI-authored provisional expectations, not human labels or adjudicated gold. It must not be supplied in a model-ranking input or used to coach the reviewer. This guide deliberately does not state which cases have zero, one or multiple sufficient passages.

Reviewer work is pending. The project author should arrange a reviewer who did not author these records. Record reviewer pseudonym/role, date, prior exposure and any discussion separately; do not publish personal identifiers. Once complete, preserve the original CSV unchanged and adjudicate differences in a new version. Do not overwrite independent judgments with author expectations.

## Judgment unit and rule

Judge **each question–passage pair independently** using only its visible passage and the question. Other messages may explain terminology or identify the scenario, but must not supply missing premises that make an otherwise incomplete passage sufficient. The task evaluates a single sufficient passage, not multi-hop inference.

Use exactly one label in `sufficiency`:

- `sufficient`: the passage itself identifies the target request and explicitly establishes the documented reason for its specified outcome. Any one such passage can answer the question; multiple positives are allowed.
- `insufficient`: it does not independently establish that explanation. It may identify the right request, describe a delay/arrival, use matching words, offer an unrelated mechanism, or explain another request.
- `ambiguous`: the target/outcome/reference or wording prevents a defensible judgment from visible text. State precisely what is missing. Do not guess from simulator truth or the author's likely intention.

Write a brief rationale for every row, pointing to the relevant wording or missing link. A shorter passage can be sufficient; a long detailed message can be insufficient. Do not use style, length, actors, citation shape, order or apparent template as a label. Do not assume every question has an answer or exactly one positive. The absence of a sufficient passage means the collection lacks evidence, not that a real cause does not exist.

## Review process

1. Read the case question and target request carefully. Do not open author labels, simulator truth, held-out v1 material or model rankings.
2. Review all eight candidate passages, entering a label and rationale for each of the eight matching CSV rows. Do not stop at the first positive.
3. Flag unclear questions separately. If a wording revision is required, preserve the original and re-review all affected rows before freeze.
4. Return the completed CSV without ranking the passages or editing source messages.
5. The coordinator compares independent judgments after submission, records disagreements, and asks for adjudication based on visible text. Author expectations may be wrong.

For a full v2 test, two independent human reviews and the protocol's author/split gates are required. Before model ranking, all ambiguous test pairs must either be resolved by human adjudication or excluded with an explicit reason in the pre-freeze exclusion log. An ambiguous pair excludes its entire question from scored cohorts; do not silently relabel it negative. Preserve excluded questions in the audit package and report how many independent incidents remain. If the issue concerns equivalence of paired questions, resolve or exclude both together. A pre-freeze cohort decision must not depend on retrieval results.

## Files

- `pilot-public.json`: reviewer-visible source packet; no gold or mechanism labels.
- `pilot-review.csv`: 48 blank judgment rows; return a filled copy.
- `pilot-author-labels.json`: separate provisional AI author expectations, not human gold.
- `review-template.csv`: header-only schema for the later full audit, with independent reviewer and adjudication fields. It is not a completed review.

No v2 performance result, human agreement estimate or readiness claim follows from this packet. The verified v1 experiment remains the submission fallback before **8 December 2026, 15:59 Dubai**.
