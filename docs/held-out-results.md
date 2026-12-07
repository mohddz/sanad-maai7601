# Held-out retrieval results

**Post hoc validity caveat.** The [shortcut audit](../results/audit/README.md) found that query-blind passage length perfectly identifies the designated support in all answerable v1 cases. These results are a descriptive method comparison within prepared synthetic windows; they do not establish explanation-sensitive retrieval. The [AI-only development pilot](../results/pilot-ai-only/README.md) is separate, exploratory and not human validated. Original metrics and rankings below remain unchanged.

The comparison asked whether equal-weight fusion of BM25 and BGE moved sufficient passages earlier than BM25 when reviewers paraphrased their questions. BM25 led on the primary metric. The experiment used the [frozen benchmark and settings](../data/benchmark/frozen.json) and verified the hashes and run settings against that record.

| Method | Paraphrase MRR@5 | Paraphrase Hit@5 | Operational MRR@5 | Operational Hit@5 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | **0.651** | **23/24** | 0.510 | 22/24 |
| Frozen BGE | 0.504 | 19/24 | 0.469 | 18/24 |
| Rank fusion | 0.617 | 22/24 | **0.513** | 22/24 |

Each wording column represents the same 24 base incidents, one answerable question per incident. Hybrid minus BM25 was **−0.033 MRR@5** on paraphrased questions. Fusion improved the reciprocal-rank score on 5 questions, worsened it on 9, and tied on 10. The paired 95% bootstrap interval over base incidents was [−0.178, +0.116], conditional on this synthetic sample. The data are compatible with a gain or a loss. The operational-wording contrast is descriptive.

On the routing slice, hybrid MRR@5 was 0.875 versus 0.792 for BM25. On the inventory and approval slices it was 0.542 versus 0.667 and 0.435 versus 0.494, respectively. Each slice contains eight paraphrases and is descriptive.

## How the rankings changed

- **Fusion hurt on a symptom that mentioned the right case.** For the paraphrase asking why the boat for `wadi-bank-h00` could not leave after preparations were done, the sufficient note records that the watch chief held the crew until the area controller endorsed launch. BM25 ranked it first. BGE ranked “Boat arrived at wadi-bank-h00” first and missed the note in the top five. Fusion moved the note to rank five. The arrival confirms the outcome without describing the hold. Query `3e30272191968ce4`.
- **Fusion helped on a paraphrased routing question.** A question asked why `wadi-bank-h15` landed back in the queue. BM25 ranked a same-request municipal map note first and the sufficient handover entry third. BGE and fusion ranked the entry first. It explains that the municipal advice desk could not send pumps and returned the case to be handled by rescue operations. Query `9d2bdeb976ab16db`.
- **A related passage can describe the wrong request.** For a query about `wadi-bed-h08` returning to the switchboard, the hybrid preferred an entry about a returned slip for `wadi-bed-h09` that mentioned the target only in a separate sentence. The sufficient note for `wadi-bed-h08` was second. Query `59c39f80e4f19771`.
- **Missing evidence is a property of the record.** On the matched case with the clearance message removed for `wadi-bed-h04`, the hybrid still put the boat arrival first. None of the candidate passages explains the wait. Six such matched versions, with 12 questions, were reviewed qualitatively and excluded from the answerable metrics. Query `0d92605eeda492e2`.

Taken together, the examples show that semantic similarity can link paraphrases to the right mechanism and can also elevate mentions that identify a related event without explaining it. The stronger lexical result is specific to these compact synthetic records with visible operational identifiers. The corpus has one authored sufficient passage per answerable case and three mechanisms. External validity and the reliability of the annotations in real incident records remain to be tested.

The [raw metrics](../results/test/metrics.json) include per-query ranks, sample sizes and the paired interval. The [full rankings](../results/test/rankings.json) include all queries, including the matched cases. Regenerate the public passage bundle to resolve citation text using the [README commands](../README.md#reproduce-the-experiment).
