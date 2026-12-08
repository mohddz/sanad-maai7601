# Paired-decision flood audit

This additive, prospective controlled test follows the original flood length-cue
diagnosis. It is newly AI-authored exercise text, not real incident records or
human-validated causal evidence. Original data and results remain unchanged.

## Collection

A separate authoring session created four construction/development windows and
24 test windows. All 12 messages per window enter the search collection. Two
different decisions about the same request each receive an operational and an
ordinary-language question. Test therefore contains 288 messages, 48 decision
tasks and 96 correlated query variants. Development checks export construction;
it does not select retriever settings or contribute to reported test metrics.

Author-defined operational family names are disjoint across the two splits. This
is not evidence of unseen linguistic styles: the same concise log grammar and
`because` connective recur in sufficient and insufficient messages. Source clocks
are fictional, undated exercise times. The author shuffled all messages once with
a documented label-independent seed before assigning clocks and source indexes.

An author support has 13–33 retrieval tokens and an insufficient record 8–44 on
test (`TOKEN` in the original ranker; these differ from whitespace counts in author
provenance). The distributions overlap, but they are not statistically matched.
Every window has a longer insufficient record. Different-decision and wrong-request
causal notes prevent a generic cause connective from uniquely identifying support.

## Review and freeze

`review-test.json` is the neutral packet. Its public SHA-256 identifies
`public-test.json`; `author-key.json` and source `kind` fields are excluded from
retrieval. Two models in separate sessions review all 576 decision/message pairs
before seeing author expectations or rankings. Raw reviews remain unchanged.
The parent session separately inspects scope and adjudicates before inference.
AI agreement is a process check, not human agreement or annotation reliability.

Source records, author expectations, raw reviews, adjudication, code, environment,
model/tokenizer hashes and fixed settings are published in a freeze before the
first reported ranking run. Any rejected decision removes both query variants;
no outcome-dependent filtering or test retuning is permitted.

## Interpretation

The audit asks whether ranking responds to which decision is questioned. Correct
top-one citations for both decisions require two different passages. Moreover,
any single shared question-blind order has mean MRR at most 0.75 when both supports
are disjoint: its best two ranks are 1 and 2. This is an oracle upper bound, not a
usable baseline. It does not depend on choosing a particular length or ID rule.

The method and control intervals resample incidents, with both decisions grouped.
They describe this synthetic collection and do not capture independent authors,
real emergency variability, human judgment error or time saved. No unanswerable
questions or abstention policy are evaluated here; the earlier missing-evidence
audits remain separate.

## Reproduction

From the repository root, with the base dependencies installed:

```bash
uv run --locked python -m sanad.evaluation.paired_flood prepare \
  --source data/paired-flood/source.json --out runs/paired-rebuild
```

Compare the rebuilt public files, neutral packets, collection and author key
byte for byte with the committed counterparts. Frozen-vector replay and scoring
commands are given in `results/paired-flood/README.md` after the first run.

All text and original code use the project MIT license. No external source logs
were copied. Upstream SciFact and model terms remain separate in `NOTICE.md`.
