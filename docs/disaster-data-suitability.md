# Suitability check for external disaster evidence

This check was performed after the original and SciFact results were known. It
does not introduce another benchmark, change labels or select a successful result.
Its question is whether a public dataset can supply independently human-judged
causal flood evidence without a new human reviewer.

## Findings

| Candidate | Source evidence | Decision |
| --- | --- | --- |
| DisastIR | The paper describes approximately 1.3 million LLM relevance judgments, with a small 96-pair human validation subset. Its separate human-labelled-source evaluation is not declared suitable as a retrieval benchmark. | Do not represent the full collection as human relevance gold. |
| DisastQA | Human refinement/answer validation is documented. Released items pair rewritten questions with passages, but omit original document IDs, event labels and retrieval qrels. Inspection found misaligned `original_query`/rationale fields and examples where requested details are absent from the paired passage. | At most a separate QA source-recovery task after further validation; not a replacement for causal flood-log evidence judgments. |
| CrisisFACTS | Human-assessed disaster facts and real streams target temporal fact summarization. The official downloader requests contact details and a data-processing agreement. | Access and labels are not an immediately interchangeable causal-retrieval benchmark. No registration or disclosure was submitted. |
| DisasterVQA / RESPONSE | Human disaster annotations concern image-based scene or commonsense questions. | Different input/task; not text evidence retrieval. |

These findings do not imply that the source benchmarks lack value for their
intended tasks. They prevent a stronger claim about this project's target task.
In particular, copying a question's paired passage as its sole gold document does
not independently establish that it is sufficient, or that all other documents
are irrelevant.

## Decision and remaining requirement

Retain the frozen experiments and their disclosed limitations. SciFact is an
externally judged scientific-document validation. The synthetic flood experiment
is a controlled comparison with a diagnosed shortcut. Neither is renamed or
presented as human-validated real flood investigation.

A target-domain validation would need source-authored emergency records,
questions derived independently of ranker outputs, evidence judgments from those
visible records, coverage of zero/multiple supports, short supports and long
distractors, same-request distractions, and candidate selection without simulator
truth. Independent human review and a prospective freeze would strengthen that
evaluation. No reviewer time savings can be inferred from ranking metrics alone.

## Primary sources

- [DisastIR paper](https://aclanthology.org/2025.findings-emnlp.97/), especially the relevance-labeling and human-validation descriptions.
- [DisastQA paper](https://aclanthology.org/2026.findings-acl.756/) and [released data](https://huggingface.co/datasets/tamuzc/DisastQA).
- [CrisisFACTS task](https://crisisfacts.github.io/) and [official download notebook](https://github.com/crisisfacts/utilities/blob/main/00-Data/00-CrisisFACTS.Downloader.ipynb).
- [DisasterVQA description](https://qcai.qcri.org/tools/disastervqa).

No candidate's data were copied into the submitted experiment and no additional
inference or annotation was performed for this check.
