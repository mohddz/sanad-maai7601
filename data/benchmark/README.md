# Sanad Evidence Benchmark v1

This is a controlled synthetic passage retrieval benchmark. It measures how early a retriever surfaces a record that answers an investigator's question about a specific operational outcome. Each case belongs to one English flood exercise.

## Post hoc validity finding

The [audit](../../results/audit/README.md) found that the designated support is uniquely longest in all 12 development and 24 answerable test cases. Descending passage length alone yields MRR@5 = 1.000. Simulator truth also selects the affected dispatch before candidate-window construction. These data support a descriptive comparison within prepared synthetic collections; retrieval success cannot establish explanation recognition independently of length, authoring style or target-window selection. Original source data and results are unchanged. A separate AI-only development pilot does not constitute a replacement held-out test or human validation.

## Source and preparation

- [cases.yaml](cases.yaml) specifies the authored questions, support entries, distractors, seeds and scenario families. The entries and evidence labels were developed with AI assistance. They describe simulated incidents and should be treated as synthetic records.
- Each base incident activates one of three simulator conditions: an inventory discrepancy, an extra release approval, or a request sent to a desk without dispatch capability. The simulator generates call, request, dispatch and arrival text. The benchmark takes up to 24 nearby entries, favoring visible mentions of the same request. A plausible authored note makes the relevant mechanism visible, and an authored lookalike adds a competing entry. The original target dispatch entry remains as a symptom for approval and routing cases. Its inventory counterpart is superseded by the authored discrepancy note.
- Gold points to one independently sufficient passage for each answerable query. The support identifies the target request and explains the outcome. Related symptoms and a similar mechanism in another request are insufficient. In matched cases the authored support is removed from an otherwise identical collection. The question wording stays the same and gold has no sufficient passage. The [pilot](../../docs/evidence-pilot.md) explains the labeling rule.
- The exporter writes ranker inputs and judgments to separate JSON files. `public.json` contains opaque IDs and observed prose. `gold.json` holds judgments, split, wording variant, mechanism and group. The model uses the case ID only to choose a collection and the passage ID for stable citations and tie-breaking. The scorer checks that rankings match the exact public bundle via a content digest.

## Coverage and split

| Split | Base incidents | Versions with support | Versions with support removed | Operational questions | Paraphrased questions | Passage instances |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 12 | 12 | 0 | 12 | 12 | 320 |
| Held-out test | 24 | 24 | 6 | 30 | 30 | 794 |

The 24 answerable test paraphrases are the primary evaluation cohort. Each split is balanced across the three mechanisms. Each held-out scenario family uses distinct seeds, changed rain or stock settings, and a different authored record format. All questions and matched versions from an incident stay in the same split. Simulator background entries use common templates across splits. Instances count passages again when they appear in matched versions.

The [freeze record](frozen.json) preserves the hashes of the authored manifest, generated public and gold bundles, inference code, and dependency lock. It records the settings before the held-out run.

The test assesses transfer within the simulator and across the authored styles. It uses one sufficient authored passage per case, a limited vocabulary and three simulated failure patterns. The benchmark supports claims about retrieving relevant records within these simulated cases. Results on the matched variants describe the candidates returned when evidence is missing. Use them as a qualitative diagnostic of forced ranking.
