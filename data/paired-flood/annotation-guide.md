# Blinded decision-specific evidence review

Read only the assigned `review-test.json` (or development packet), this guide and
the collection protocol. Do not open source records with author kinds, author-key,
other reviews, adjudication, model rankings or results. These are synthetic English
flood exercise messages; no message is presumed true beyond what its text states.

Each window has two distinct questions about the same request. The operational and
ordinary wordings intend the same question. Label every decision/message pair:

- **sufficient**: this single message explicitly links the target request, the
  decision/outcome asked about, and its reason. Ordinary paraphrase is allowed.
- **insufficient**: any of those is missing; same-request status updates, another
  decision's cause, another request's problem, and shared words do not suffice.
- **ambiguous**: the message or either wording admits materially different scopes
  and the sufficiency decision depends on choosing one.

Do not borrow an outcome from the question's presupposition. Do not join messages.
An explicit cause of reduced quantity does not explain why dispatch was held;
approval of a release does not explain a later return unless this message says so.
The same message can be sufficient for more than one question only when it alone
actually establishes both requested decisions and causes. Do not force one gold.

Check each operational/ordinary pair for equivalent target and outcome. Record
query issues separately even if your message labels are otherwise clear. Do not
silently repair a question. The adjudicator will resolve or exclude before ranking.

## Output

Write JSON with `reviewer`, `model`, `public_sha256` copied from the packet,
`judgments` and `query_issues`. Each judgment has `decision_id`, `passage_id`, `label`
and a concise rationale grounded in this message. Include all 12 messages for each
decision, even insufficient ones. Each query issue has `decision_id`, `issue` and
`severity` (`low`, `medium` or `high`). Add `blinding` if desired. Record the actual
model/session identity; do not invent a model version you cannot verify.

Keep the raw review unchanged after saving. Both reviews are AI judgments, not a
human validation or an estimate of annotation reliability. Do not commit, push,
download anything, run retrieval or start subagents.
