# Evidence benchmark v2: prospective protocol

**Status: design only.** No v2 test data, human judgments, freeze record or results are supplied by this protocol. All author recruitment and review gates below are pending. This is a separate version; v1 remains unchanged and is the submission fallback. The deadline is **8 December 2026, 15:59 Dubai time**.

## Question and claims

Can BM25, frozen BGE and equal-weight reciprocal rank fusion locate a passage that independently explains a named request's observed outcome, when record length, style and identifiers do not reliably identify the answer? The primary comparison remains fusion minus BM25 in MRR@5 on answerable paraphrased questions. v2 is a small controlled synthetic benchmark, not evidence of operational usefulness or real-report generalization.

Design is motivated by generic shortcut risks, not adaptation to v1 held-out questions, passages, templates, styles or per-query errors. v1 test has already been exposed: it cannot become untouched by renaming it. Do not use it to author v2 records or select a ranker. Do not inspect ranker outputs while constructing or labeling v2.

## Proposed cohort and workload

Target **30 independent incidents: 12 train, 6 development, 12 test**, balanced across inventory, authorization and routing scenarios. Every incident has two independently reviewed equivalent questions: an operational wording and an ordinary-language paraphrase. Incidents, not questions or passages, are independent sampling units. This target is a feasibility ceiling for the current deadline, not a power calculation or guarantee of precise estimates; 12 test incidents imply wide uncertainty.

The authored design allocates, within each split, one third of incidents to zero sufficient passages, one third to one, and one third to two or more. Train/dev/test allocations are therefore 4/4/4, 2/2/2 and 4/4/4. These are prospective scenario intentions, **not gold labels**. Text review can disagree; preserve actual labels and report achieved counts. Never insert/delete a passage or discard an incident merely to hit a quota after labeling. Anticipate roughly 12–24 passages per collection and 720–1,440 question–passage judgments for one complete review. Window rules determine actual counts; do not pad or truncate for these estimates.

A smaller achieved sample must be declared as an incomplete exploratory pilot. Do not retain only answerable or easy cases, or silently reduce a cohort after seeing outputs. Any protocol revision records its rationale, date and affected artifacts before ranking.

## Collection construction, independent of truth

1. Before writing records, register each incident's public start time, target request reference and public outcome event (for example, the visible release, return or non-release status). Select incidents by these public eligibility criteria, never by injected-fault activation or whether a desired answer can be found.
2. Take **all messages timestamped from two hours before through two hours after that public outcome**, inclusive, within that exercise. For an unresolved request, use a predeclared public end-of-shift status time. Break equal timestamps by source sequence. Do not privilege same-request mentions or use a gold-containing window.
3. Segment once by original message/coherent log entry, before labels. Retain each complete message; deduplicate exact repeated source records by a logged deterministic rule. Do not merge snippets to manufacture sufficiency. Record any objectively corrupted-source exclusion before review and retain an exclusion log.
4. Author whole collections from independent incident outlines and record conventions, not one support sentence added to a stock negative collection. Include routine traffic, incomplete explanations, outcomes without reasons, and plausible wrong-request lookalikes. Explicitly disclose all authored content.
5. Export only opaque, label-independent citation IDs and visible text. Keep source paths, scenario names, fault metadata, source ordering features and gold separate. Generate opaque IDs from a frozen random assignment unrelated to labels; do not encode length, relevance or mechanism.

## Shortcut-resistant authoring and audit

Assign brief/medium/long messages and record styles across the **whole collection**, before relevance judgment. All three can be sufficient or insufficient. Include short sufficient entries, long insufficient entries, and same-style lookalikes about another request. Some insufficient messages should contain the target reference and plausible mechanism vocabulary. Avoid a unique 'explanation voice', field name, actor, formatting convention or timestamp position reserved for positives.

After blind human labeling, report by relevance: token/character length distributions, style/actor counts, request-ID presence and number of positives per question. Audit every candidate, including simulator-generated background. Do not assert balance from design intentions alone. If a pre-ranking audit reveals a shortcut, revise the **authoring rules for the whole affected cohort**, repeat independent review, and version the change; never select passages from model performance.

Predeclare diagnostic rankers: (a) query-blind passage length descending and ascending, using whitespace-delimited token counts; (b) ID-only retrieval that strips all words except operational request identifiers from queries and passages; (c) opaque-citation-ID ascending, with no text. Run these on dev during design and once on test after freeze, alongside the full rankers. Report their MRR@5/Hit@5 and paired contrasts. With small collections and multiple positives, chance Hit@5 can be high: use an analytic or random-ranking reference with 10,000 draws and seed 760102 conditional on each collection's size and positive count. Strong ID matching can also be legitimately useful. **No guaranteed below-chance score or automatic pass threshold is assumed.** A strong diagnostic limits semantic-reasoning claims and requires explanation; do not regenerate test data until a baseline loses.

## Authors, reviewers and split isolation

A named human author prepares train/dev records without test access. A **different named human author**, without train/dev text or v1 held-out access, prepares test records using this protocol and independent outlines. Whole incident families, near duplicates, shared record templates and wording families stay in one split. Record author independence, disclosure of AI assistance and a manual cross-split overlap audit; a seed change or a different AI session does not establish independence.

At least one human reviews **every question–passage pair**, blind to simulator truth, intended answerability, author hints and model rankings. A second human who did not author the relevant test records independently labels **all test pairs**, plus a prespecified 20% sample of train/dev incidents. Sample with a recorded seed before first review. Review equivalent query forms separately; resolve a mismatch in the questions' intended meaning before freeze. Report raw agreement, disagreement counts and an appropriate agreement statistic alongside class prevalence; preserve both original judgments and adjudication. Every disputed test label is adjudicated before release; unresolved ambiguity stays marked and is excluded only by a documented predeclared ambiguity rule.

**These human roles are pending. AI-written records, AI reviews, subagents and the project author reviewing their own text do not satisfy independent-human gates.** If independent authors/reviewers are unavailable, state that limitation and treat the corpus as an exploratory pilot; do not claim independently authored held-out validation.

## Freeze and evaluate

Before any test ranking, save a timestamped `freeze.json` containing UTC and Dubai timestamps; protocol version; reviewer sign-off references; split/family assignments; corpus/label/exclusion hashes; inference-code and dependency-lock hashes; exact BGE revision; tokenization, BM25 and fusion settings; tie-breaker; diagnostic definitions; random seeds; primary cohort and interval procedure. Save the corresponding commit and immutable artifact hashes; a self-reported timestamp alone is not external proof of timing. Record that no test outputs were inspected. Human approval must be real, never generated.

Use the same collections, queries, boundaries and top-five budget for every ranker. Freeze settings using train/dev only, then run test once. Score answerable paraphrases with MRR@5 and Hit@5, accepting any independently sufficient passage. Report all denominators and zero/multiple-positive counts. Use 10,000 bootstrap replicates with seed 760103 over **whole base incidents**, keeping both wordings together, for the primary paired contrast; report the resulting interval as conditional on this small synthetic cohort. Operational wording and mechanism slices are descriptive. For zero-positive questions, report returned citations qualitatively; do not count forced ranking as valid abstention. Any abstention experiment needs a separate frozen threshold/protocol selected without test labels.

A discovered software defect may justify a documented corrected rerun retaining both artifacts; a disappointing result does not. Do not tune after test or present the best rerun as the sole evaluation.

## Readiness gates and submission fallback

| Gate | Evidence required | Current status |
| --- | --- | --- |
| Author independence | Named human train/dev and separate test authors; access declarations | Pending |
| Public collection rule | Registered incident/outcome/window rules and exclusion log | Pending |
| Complete annotation | All-passage human audit; independent test review; adjudication | Pending |
| Shortcut/split audit | Length/style/ID summaries, grouped families, overlap review | Pending |
| Reproducible freeze | Timestamped hashes, exact settings, real reviewer sign-off | Pending |
| Test execution | One frozen run, diagnostics and saved per-query artifacts | Not run |
| Submission | Clean reproduction, report/commit agreement, grader access, receipt | Pending |

By **7 December at 18:00 Dubai**, assess whether the remaining gates and clean reproduction can finish with time for PDF and upload verification. If they cannot, retain the verified v1 experiment as the final submission and describe v2 only as planned future work or an explicitly incomplete pilot. Do not trade the **8 December 15:59 Dubai** deadline for unreviewed data. No v2 claims enter the report until supported by saved artifacts and completed gates.
