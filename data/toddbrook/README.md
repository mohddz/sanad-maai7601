# Toddbrook authentic-text case study

This is an additive source-authenticity check selected after earlier Sanad results,
not a replacement primary experiment or a benchmark with human relevance labels.
All questions search the same 177 retained narrative passages from one real
reservoir-safety investigation. Questions and judgments are AI-created; source
prose is human-authored.

## Source and reuse

Professor David Balmforth, *Toddbrook Reservoir Independent Review Report*, dated
10 February 2020, released by Defra on 16 March 2020. © Crown copyright 2020.
Contains public sector information licensed under the Open Government Licence v3.0.

- [Official publication](https://www.gov.uk/government/publications/toddbrook-reservoir-incident-2019-independent-review)
- [Original PDF](https://assets.publishing.service.gov.uk/media/5e6f3f56d3bf7f2690785d52/toddbrook-reservoir-independent-review-reporta.pdf)
- [Licence and attribution](UPSTREAM-LICENSE.md)
- [Official scope](https://www.gov.uk/government/publications/toddbrook-reservoir-incident-2019-independent-review/terms-of-reference-review-of-toddbrook-reservoir-incident)

The review concerns design, operation, inspection and maintenance. Its terms
exclude incident response; this corpus is not described as response logs. The
report-level OGL notice supports reuse of Crown narrative, not blanket reuse of
third-party figures or reproduced quotations. The full PDF is not redistributed.

## Corpus fixed before questions

The [source manifest](source-manifest.json) records the PDF hash, positions and
reproducible extraction rules. All eligible narrative in printed pages 1–50 (PDF
5–54) was considered before any question was authored. Curation removes headers,
footers, tables, captions, reproduced quotations and fragments conservatively.
It merges 23 cross-page continuations and splits paragraphs over 240 whitespace
words at sentence boundaries. The result contains 177 passages and 13,074 words,
with 243 exclusions documented by source position/hash without excluded text.
Some eligible quoted report terminology is also lost under this conservative rule.

Text wording is unchanged apart from layout whitespace. Exact page/line/character
spans reconstruct every passage. IDs depend on the source hash and those spans,
not questions or relevance. Public copies uniformly prepend the published report
title; this adds document identity, not evidence from another paragraph.

The fixed corpus was published at `d1b205c` before question authorship. The author
then proposed 12 questions with four initial targets in each source-length tertile.
These targets are not gold. Two blinded AI matrices label all 2,124 query/passage
pairs and include alternative supports and scope concerns. Blinding is documented
through process and self-attestation, not technical isolation or human validation.

## Adjudication before inference

One question is excluded because its spillway-specific attribution is not
independently established by the staff-account paragraph. It remains in inference.
Primary scoring uses 11 answerable questions and 12 sufficient links. No source
paragraph or question was rewritten after review.

A bare summary-list recommendation is treated strictly as insufficient because
its normative framing depends on an outside heading. The primary question still
has two explicit supports. A second frozen relevance file includes the summary
item, to show the effect of this looser reading. Both label sets are frozen before
ranking; neither can be selected retrospectively to favor a result. See raw reviews,
[comparison](reviews/comparison.json) and [adjudication](adjudication-provenance.json).

This is one report/event, with correlated questions. Scores are descriptive;
there is no event-level uncertainty estimate, human annotation reliability,
measured reviewer benefit or broad transfer claim. Source/model pretraining
exposure is unknown. Qualification and attribution in the report must be retained
when interpreting retrieved passages.

## Reproduce preparation

Base preparation needs only the frozen project environment:

```bash
PYTHONPATH=src uv run --locked python -m sanad.evaluation.document_case prepare \
  --paragraphs data/toddbrook/paragraphs.json \
  --questions data/toddbrook/questions.json --out runs/toddbrook-prepared
```

For raw-PDF extraction, download the linked original, verify SHA-256
`670ffe77eddf5c6ba4198a0b92e865f93244270391faf256486c8d3b0909e594`, and run
`scripts/extract_toddbrook.py --pdf <path> --output <new-directory>` with
PyMuPDF 1.27.2.3. This extraction dependency is separate from the unchanged
retrieval lockfile. Canonical paragraph/exclusion/manifest files allow assessment
without downloading or redistributing the whole PDF. Ranking/replay commands and
first-run outcomes are recorded in `results/toddbrook/README.md`.
