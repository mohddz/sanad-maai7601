# External original-SciFact-development validation

This is a supplementary validation of the existing retrieval implementations on
externally human-annotated scientific evidence. It is not the official BEIR test
evaluation and does not validate flood-domain explanation finding.

The [pre-results protocol](../../docs/external-scifact-protocol.md) fixes the methods,
eligibility and controls. The original flood experiment remains unchanged.

## Data and provenance

- All 5,183 original title-plus-abstract records form one shared candidate corpus.
- All 300 original development claims are ranked, unchanged.
- The 188 claims with annotated SUPPORT/CONTRADICT evidence contribute MRR@5 and
  Hit@5; their 209 claim-document evidence links are used in full.
- The other 112 claims have no annotated evidence. They remain in inference but
  are excluded from those denominators. This is not an answerability test or proof
  that no relevant document exists anywhere in the corpus.
- Gold comes from `evidence`, never `cited_doc_ids`. Supporting and contradicting
  evidence both count as relevant. This evaluation retrieves evidence documents;
  it does not predict stance or select rationale sentences.

`source/` preserves the exact two inputs from the original archive.
`source-manifest.json` records the official URL, archive/member checksums,
attribution and adaptation. `prepared/public.json` contains only document text,
claim text and IDs; `prepared/labels.json` is for the scorer. `freeze.json` records
data, protocol, code and the six pinned model/tokenizer file hashes before inference.

## Reproduce

Install the locked environment with `uv sync --locked --extra nlp`. Rebuild the
public export and labels without model inference:

```bash
uv run --locked python -m sanad.evaluation.external prepare \
  --corpus data/external-scifact/source/corpus.jsonl \
  --claims data/external-scifact/source/claims_dev.jsonl \
  --out runs/scifact-prepared-check
```

Compare its three JSON files with `prepared/`. To run the frozen encoder locally,
use the model directory at the pinned revision shown in `model-snapshot.json`:

```bash
uv run --locked --extra nlp python -m sanad.evaluation.external_run \
  --freeze data/external-scifact/freeze.json \
  --freeze-commit FREEZE_COMMIT \
  --model-dir /path/to/pinned/bge-small-en-v1.5 \
  --out runs/scifact-reproduction
```

The results README supplies the exact freeze commit. Recompute rankings and full
fusion offline from the published embeddings, without Torch or Transformers:

```bash
uv run --locked python -m sanad.evaluation.external_replay \
  --public data/external-scifact/prepared/public.json \
  --run-dir results/external-scifact --out runs/scifact-replayed-rankings.json
uv run --locked python -m sanad.evaluation.external score \
  --public data/external-scifact/prepared/public.json \
  --labels data/external-scifact/prepared/labels.json \
  --rankings runs/scifact-replayed-rankings.json --out runs/scifact-replayed-metrics.json
```

Output paths must not already exist. Saved embeddings are an audit artifact, not a
fine-tuned model. They permit recomputing both complete component rankings before
fusion. The published citation order is the source-ID lexical order for ties.

## Adequacy and limits

Unlike the authored flood packets, these claims, abstracts and evidence annotations
come from the SciFact dataset authors. The annotation process used scientific
annotators, verification of claims they had not written, peer/expert review and a
separate reannotation sample (see the source paper). We perform no new human
annotation and do not claim the authors' agreement statistics as our own.

The scientific domain and document-level labels differ from Sanad's single-log
causal sufficiency task. Abstracts may require several sentences to supply evidence.
Annotation is not exhaustive over the corpus, related claims can share evidence,
and this public dataset predates BGE; prior model exposure, including to scientific
text, cannot be excluded. No parameters, models, subsets or labels are selected in
response to the external scores. The claim bootstrap is conditional on this fixed
collection, not a guarantee of transfer to future flood logs.

## Attribution and licenses

David Wadden, Shanchuan Lin, Kyle Lo, Lucy Lu Wang, Madeleine van Zuylen,
Arman Cohan, and Hannaneh Hajishirzi. 2020. *Fact or Fiction: Verifying Scientific
Claims*. EMNLP, 7534-7550. https://aclanthology.org/2020.emnlp-main.609/

Original claims and evidence annotations are CC BY 4.0. The S2ORC abstracts are
ODC-By 1.0. The source-specific terms are preserved in [UPSTREAM-LICENSE.md](UPSTREAM-LICENSE.md).
The original schema is preserved in [UPSTREAM-SCHEMA.md](UPSTREAM-SCHEMA.md).
Adaptation here joins original text into documents and exports source judgments;
no claim wording, abstract sentences or judgments are rewritten.
