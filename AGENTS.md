# Sanad repository guidance

Read [CLAUDE.md](CLAUDE.md) for the command set, experiment requirements, and branch rules. In the full course workspace, use the [final project plan](../02%20-%20Final%20Report/final-project-plan.md) for phases and submission milestones.

- Deliver one evidence retrieval experiment on English flood exercise logs. Compare BM25, frozen `BAAI/bge-small-en-v1.5`, and reciprocal rank fusion on the same passage collections and questions. The primary comparison is hybrid versus BM25 on MRR@5 for held-out paraphrased questions.
- Ranking takes a dedicated export of analyst-visible text and opaque citation IDs. The existing `public_view()` and `events.jsonl` include structured fields, and the old exercise path contains injected fault IDs. Exclude those fields and paths from inference. The evaluator alone joins relevance labels to rankings.
- Label evidence from the supplied text. A longer ETA or a fault tag does not establish a mechanism. Group related incidents, query variants, and wording families in the same split, and freeze the benchmark and settings before test.
- Save the data manifest, model revision, configuration, and per-query rankings so the report table can be reproduced from the submitted commit. Use feature branches targeting `dev`. Only the author merges into `main`.
