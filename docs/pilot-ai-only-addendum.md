# AI-only exploratory pilot: scope and strict evidence rule

**Status, 7 December 2026:** no human reviewer is available. The user authorized proceeding with an honestly labeled AI-only exploratory development pilot. This addendum supersedes the human-review prerequisite **only for running this six-incident pilot**. It does not satisfy or remove the independent-human authoring, review and other readiness gates for the full [v2 protocol](benchmark-v2-protocol.md). It does not turn this packet into a held-out test.

The original packet, annotation guide, blank review form, author expectations and both AI reviews are preserved. No packet text was repaired to resolve a label issue. No ranker output was read or run during this adjudication. The adjudicating Codex agent previously authored the packet and author expectations; this is **not a blinded or independent adjudication**. Cross-model agreement can reproduce shared mistakes and is not human inter-annotator agreement or a reliability guarantee.

## Rule fixed before pilot ranking

A sufficient passage must itself:

1. Identify the target request.
2. State the observed outcome or status at issue.
3. Connect that outcome/status to an explanation.

The question's presupposition cannot fill in an omitted outcome. Ordinary semantic paraphrase, within-passage reference resolution and a clearly expressed explanatory relation are allowed; an exact causal connective is not mandatory. Facts from other passages, simulator truth or the author's intended mechanism are not allowed. A missing required premise is insufficient; genuinely unresolved interpretation remains ambiguous. An ambiguous pair excludes its **whole question** from scored cohorts, and the exclusion must be frozen before ranking.

## Adjudication of all 48 pairs

`data/benchmark-v2/pilot-adjudication.json` contains a fresh rationale for every pair. The final AI-only labels are **5 sufficient, 43 insufficient, 0 ambiguous**. Four questions have at least one sufficient passage; two have none. q103 retains two alternatives. No question is excluded for ambiguity. These are adjudicated AI judgments under an explicitly chosen rule, not human-validated gold.

One of the six initial positive labels changes:

| Query / passage | Final decision | Reason |
| --- | --- | --- |
| q105 / `da19981287dc242a` | Insufficient | The duplicate promised inventory entry is explicit, but a release/collection/supply failure is not. The question cannot supply that omitted status. Both earlier AI reviewers accepted this passage under a looser reading; Fable explicitly identified this rule-dependent issue. |

The other Fable borderline flags were reconsidered:

- **q101 / `52442057e5784f54`: sufficient.** “Remained parked” and inability to issue keys explicitly establish a held release, with the missing signature explicitly explaining it. Eventual release need not be established to explain the observed hold.
- **q103 / `c24be00d13a5349a`: sufficient.** The account identifies M552, states it needed dispatch allocation, and describes mistaken receipt and return of the form within the same passage. This supplies a return, unmet allocation status and misdelivery explanation without another record. A missing “because” does not alone make a passage insufficient.
- **q102 / `e2a39dd006470519`: insufficient.** “Entry was entered after the scheduled time” need not mean actual departure was late. Neither interpretation supplies a reason, so the final label does not depend on choosing between those readings.

This rule clarification, not retrieval performance, caused the changed label. Zero ambiguity is a result of this adjudication, not evidence that independent humans would agree. The packet remains small, deliberately constructed and potentially easy to solve through superficial cues.

## Freeze and interpretation

Before any ranking, populate the adjudication's `public_digest` using `PublicBundle.digest()`, then freeze the packet, adjudication, addendum, inference settings, diagnostic definitions and code/dependency hashes in a timestamped artifact. Preserve the original reviews and their hashes. The digest placeholder is not a valid freeze and must not be silently accepted by the scorer.

Ranker and shortcut-baseline outputs can then be reported only as **exploratory development-pilot diagnostics**. Report the exact answerable denominator, zero-positive cases, scoring exclusions and retained multiple-positive case. Do not claim untouched-test generalization, successful shortcut removal, human validation, statistical power or full-v2 readiness. Do not modify labels or select another packet based on which method wins. A future human review may overturn these labels; it must create a new version rather than overwrite the provenance.

The verified v1 experiment remains the submission fallback. The deadline is **8 December 2026 at 15:59 Dubai time**; this pilot does not justify delaying upload or changing unsupported claims in the report.
