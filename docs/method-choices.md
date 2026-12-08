# Method choices and interpretation

The project compares two complementary retrieval signals on the same inputs:
lexical matching of operational terms/identifiers and semantic matching across
different wording. These are fixed reference implementations, not a search for
the highest possible score on the observed test sets.

## Why these settings

- **BM25, k1=1.2 and b=0.75:** conventional starting values keep the lexical
  comparator recognizable and reproducible. They were not selected using test
  results. The later b=0 sensitivity is explicitly post hoc and shows that the
  synthetic length distribution affects this comparison; it does not replace the
  original run. There is no claim that these settings are optimal for short logs.
- **Frozen BGE-small-en-v1.5:** a compact English encoder permits local CPU
  inference and separates use of pretrained semantics from adaptation to a very
  small project-authored dataset. Its query instruction, normalized first-token
  embeddings and maximum length follow the model's interface. The encoder was
  also used in the course retrieval lab. The pinned checkpoint and complete local
  tokenizer/model hashes permit checking which representation produced the run.
- **Equal-weight reciprocal rank fusion, k=60:** a literature reference setting
  combines ranks without fitting incompatible lexical/cosine score scales. Using
  complete component lists prevents candidate pruning from silently changing the
  method. Fixed equal weights expose whether the signals complement each other;
  they do not imply equal quality on every collection.
- **Five citations:** this defines a small inspection budget, not a measured
  human time limit. MRR@5 rewards an early first annotated evidence passage and
  Hit@5 reports whether any appears within that budget.

Development already disfavored fusion. The project retained its fixed comparison
and reported the negative held-out outcome instead of changing weights until the
test favored the hypothesis. No method was selected or fine-tuned on SciFact.

## What the results can establish

The flood task's observed method ordering is conditional on truth-selected local
windows and authored support notes. The perfect length control prevents interpreting
its high scores as demonstrated explanation recognition. The post hoc validity
audit is a scientific output in its own right: it identifies a benchmark that can
reward a query-blind shortcut and shows why identical inputs do not remove that
confound.

The external scientific-document run checks the same implementations against
published human evidence judgments and a full collection. It cannot replace
independent judgments of causal evidence in real flood records. The primary flood
paraphrase comparison favors BM25 numerically, whereas SciFact favors BGE. The
secondary operational flood wording narrowly favors fusion. This is collection
and wording sensitivity, not a universal method ordering.

Post hoc component contrasts and inspection-budget curves use only saved rankings.
Their query-bootstrap intervals are conditional on this corpus and its incomplete
judgments; related claims and multiple comparisons limit inference. A point score
below BGE does not establish that fusion is worse in a new population.

## Known benchmark overlap

The original SciFact development claim texts and corpus also underlie the
BEIR/MTEB SciFact test. Our relevance definition uses only original annotated
SUPPORT/CONTRADICT evidence and therefore differs from the official retrieval task.
The [pinned BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5/blob/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/README.md)
already reports MTEB SciFact results. Thus source labels are independent of this
project, but the benchmark is not unseen to the model-development process.
Training on these particular claims has not been established or excluded. Do not
call this a contamination-free or newly held-out model-generalization test.

## Environment and package scope

The delivered package covers simulation records, public ranking inputs, retrieval
and evaluation. Unused proposal learning-loop scaffolding has been removed; the
broader system remains future work and is recoverable from Git history.

The published lockfile is itself a hashed frozen artifact. The `nlp` extra retains
its historical compatibility dependencies so all four freeze validations remain
reproducible. Actual encoder inference imports `torch` and `transformers`; the
package's base dependencies suffice for BM25 and offline embedding replay. The
old OpenAI, Datasets and SentenceTransformers dependencies are not implemented
project features or requirements for the base replay path.

References: Robertson and Zaragoza (2009), *The Probabilistic Relevance Framework:
BM25 and Beyond*; Cormack, Clarke and Büttcher (2009), *Reciprocal Rank Fusion
Outperforms Condorcet and Individual Rank Learning Methods*; BAAI's pinned model
card; Wadden et al. (2020), *Fact or Fiction: Verifying Scientific Claims*.

## Additive paired-decision audit

The subsequent prospective audit keeps all three rankers fixed and asks two
different decisions in each complete authored window. This directly tests the
query dependence absent from the original single-gold design. Overlapping length
ranges and shared causal/identifier cues weaken the original shortcut; they do
not statistically match every feature or establish human-valid labels.

Fusion improves ordinary-wording early ranking in the frozen test, but correctly
resolves both decisions first in only four of 24 windows. Its frequent top-one
status updates indicate that similarity is not a causal-sufficiency constraint.
The known query-blind oracle bound and every planned control are reported, even
where they limit the favorable component comparison. No methods were tuned on
the new test and no later re-authoring selected a successful result.
