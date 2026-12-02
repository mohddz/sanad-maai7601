# Phase 1 evidence pilot

Sanad retrieves passages that help an after-action reviewer explain a particular operational decision in one English flood exercise record. The pilot checks that the question can be answered from visible text and that both the lexical and semantic retrievers can use the same inputs.

## What the simulator exposes

Ran seeds 0–9 with the default island settings at the `de02f01` simulator revision. For each seed, ran one control and one exercise per individual fault. A tagged dispatch indicates that the simulator recorded an effect. It does not establish that the analyst can identify the mechanism.

| Condition | Runs with tagged dispatch | What the analyst can see |
| --- | ---: | --- |
| Control | 0/10 | No inventory discrepancy line in these runs. |
| Inventory discrepancy | 10/10 | All ten have a visible mismatch between listed inventory and deployable pumps. The wording does not establish why the register became inaccurate. |
| Extra approval | 10/10 | The dispatch entry contains an ETA, and the dispatch code gives no account of the approval step. |
| Misrouting | 10/10 | The dispatch entry contains an ETA, and the dispatch code gives no account of a routing error. |

Seed 0 produced these excerpts:

> Register shows 3 pump(s) available; pump promised for wadi-bed-h07, but none can be released.
>
> Boat released for wadi-bed-h11, expected on scene in 3 h.
>
> Pump released for wadi-bed-h00, expected on scene in 2 h.

The last two excerpts record a symptom. A genuine clearance message or a return from the receiving desk can make the delay explainable. Add those as authored or rendered traces and record their provenance in the benchmark. Keep matched variants where the trace is missing. [Dispatch implementation](../src/sanad/island/exercise.py) · [Fault implementation](../src/sanad/island/faults.py)

## Rule for evidence judgments

Label a passage sufficient when the visible text identifies the target request or decision and explains the outcome the question asks about. An operational diagnosis such as a register discrepancy can answer a question about a promised pump that could not be released. The same passage may be insufficient for a deeper question about how the register got out of date. A passage about the right mechanism in another request is insufficient.

Segment records into original messages or complete contiguous entries before labeling. List every independently sufficient passage for an in-scope question. When the record lacks a sufficient passage, leave the gold list empty and record the reason. Exclude questions that require several separate passages jointly. Review the visible records before seeing model rankings. Record injected, activated and textually discoverable conditions separately in evaluation data.

| Pilot question | Sufficient passage | Insufficient passage |
| --- | --- | --- |
| Why was a pump promised for R07 but unavailable at dispatch? | “The board listed three pumps free when R07 was accepted. Field check found every unit already assigned. No pump for R07.” | “R07 pump request still open at shift handover.” |
| What kept the boat for R11 from leaving staging? | “R11 crew ready 09:10. District clearance required. Held at jetty until clearance came through at 10:40.” | “R11 boat ETA revised to 3 h.” |
| Why did the pump request for R19 sit between desks? | “Municipal desk returned R19. It has no pump fleet. Duty officer resent the request to Civil Defence, which dispatched a pump.” | “Municipal desk returned R21 and redirected it to Civil Defence.” |

The table is authored for the pilot. For a matched missing-evidence check, remove the R11 clearance message and retain the ETA line and unrelated messages. The same question then has no sufficient passage, even if the simulator still records an approval delay. These examples belong to development only.

## Benchmark and ranker interface

- The public bundle supplies `case_id`, passages with `passage_id` and `text`, and queries with `query_id`, `case_id` and `text`. Include operational request identifiers and timestamps only if they appear in the visible prose. Treat opaque IDs as join and citation keys.
- Rank only within the query’s case. Return the query ID, ranked passage IDs and scores. Use the same text and passage boundaries for BM25, BGE and rank fusion. Apply one tie rule independent of gold and source order.
- Evaluation data separately stores sufficient passage IDs, question wording variant, scenario group, split and discoverability audit. Keep private simulator fields, source paths and relevance judgments out of ranking. Keep each incident, its variants and its wording family within a single split.
- Return up to five passages. On answerable held-out paraphrased questions, MRR@5 gives `1/r` for the first sufficient passage at rank `r` and zero for a miss. Hit@5 records whether the top five contain any sufficient passage. Keep missing-evidence cases as a qualitative diagnostic because the rankers return candidates even when the record is inconclusive.

Phase 2 uses this rule to build and audit the benchmark. Phase 3 uses the same public bundle to build the three rankers. Freeze the test labels and ranker settings before the held-out experiment.
