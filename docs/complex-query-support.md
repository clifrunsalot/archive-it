# Complex query support

Complex-query improvements are selected by the request and the structure of the
saved document text. They are not enabled for every document or every question.
They do not require re-running extraction, but they can only use the text that
was successfully extracted.

## What applies where

| Query path | Scope | Requirements and limitations |
| --- | --- | --- |
| Quiz report | Requests for question totals, math-related question totals, and generic prescription drug names per quiz | Requires explicitly selected quizzes with recognizable question numbers, choice markers, and answer markers. Counts come from the saved text. Math-related questions are identified from calculation cues and classified by the configured model. Drug names are matched against the bundled US FDA Orange Book/Purple Book vocabulary; the report does not infer a generic name from a brand. |
| Structured surgery timeline | Requests for pre- and post-operation activities in sequence | Applies to surgical guides whose extracted text contains recognizable phase, timing, and activity evidence. It orders comparable timings and numbers each phase. It does not provide equivalent extraction rules for unrelated timelines, such as project schedules or lease dates. |
| Other ordered or step-by-step requests | Ordered requests that do not match the surgery timeline | Routed to whole-document summary rather than focused passage retrieval. This can help with other document types, but a summary is not a validated exhaustive inventory or a guaranteed sequence reconstruction. |
| Shared synthesis/checkpoint validation | Synthesis operations that save validated results | Cached synthesis results are checked against the current parser before reuse. An incompatible cached result is regenerated. This protects cache correctness; it does not make the underlying model interpretation exhaustive. |

## Practical guidance

- Select the documents to review. The quiz-report path requires explicit
  document selection.
- Keep requests specific to the desired structured result. The dedicated quiz
  path recognizes requests for counts per quiz and generic prescription drug
  names; it is not a general-purpose document table builder.
- For a different repeated structure (for example, invoice line-item totals or
  medication schedules), a dedicated parser or validated extraction workflow
  may be needed. Do not assume quiz or surgery rules apply to it.
- Check extraction warnings and verify results against the original document.
  Partial PDF extraction, missing pages, or lost table/layout relationships can
  invalidate counts and lists even when the query completes successfully.

## Relevant implementation

- Quiz request routing: [`document_query.py`](../document_query.py)
- Quiz parsing and report generation: [`document_quiz.py`](../document_quiz.py)
- Bundled drug vocabulary and rebuild script:
  [`quiz_us_rx_names.txt`](../reference/quiz_us_rx_names.txt) and
  [`build_quiz_drug_reference.py`](../scripts/build_quiz_drug_reference.py)
- Structured activity timeline and synthesis checkpoints:
  [`document_synthesis.py`](../document_synthesis.py)
