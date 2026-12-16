# Archive It technical guide

Start with the [README](./README.md) for installation and a quick introduction.
Use this guide for commands, workflows, limits, and implementation details.

All shell examples run from the repository root. Replace uppercase placeholders
such as `DOCUMENT_ID` with values from your catalogue.
`VERSION_ID` must be an integer returned by `versions`. Examples use a
macOS/Linux shell.

## Contents

- [Local models and dependencies](#local-model-configuration)
- [Import, index, search, and ask](#personal-document-catalogue-and-querying-phases-1-5)
- [Query planning and chat](#query-planning-presentation-and-interactive-sessions)
- [Summaries and comparisons](#whole-document-summaries-and-comparisons-step-4)
- [Experimental enumeration](#explicit-enumeration-step-5)
- [Quote-backed inventory records](#evidence-backed-inventory-foundation-step-6-experimental)
- [Review inventory candidates](#human-acceptance-of-inventory-candidates)
- [Typed facts and deterministic queries](#typed-facts-corrections-and-deterministic-record-queries)
- [Guided workspace](#guided-document-workspace)
- [Fact workbench](#interactive-fact-workbench)
- [Calculation previews](#calculation-preview-and-explicit-execution)
- [Natural-language fact proposals](#natural-language-reviewed-fact-proposals)
- [Extraction and provenance](#supported-extraction-and-provenance)
- [Quality and limitations](#quality-and-limitations)
- [OCR setup and limits](#local-ocr-setup-and-limits)
- [Ollama in Docker](#ollama-in-docker)
- [Warning chatbot](#run-and-rebuild)
- [Logging](#logging)
- [Tests](#tests)
- [Dependency validation and Chroma exception](#validated-dependency-upgrade-and-temporary-chroma-exception)

## Local model configuration

- Install pinned dependencies from `requirements.txt` into a virtual environment.
- Use a fresh environment when checking the dependency set. Installing the
  manifest does not remove older OpenAI or Unstructured packages.
- The application connects to Ollama at `127.0.0.1:11434` and ignores proxy
  environment settings.
- Source text and questions go to that service. A cloud-backed model or alias
  can relay them externally; general model restrictions are not enforced.
- LangSmith tracing and optional Chroma telemetry are disabled.
- Models must already be installed. The application never downloads them.
- Archive It does not reconfigure or restart Ollama, disable its cloud features,
  modify installed models, or install machine-wide network restrictions.
  Existing medical-workflow verification remains unchanged.

| Role | Default model | Override |
| --- | --- | --- |
| Personal answers, summaries, and comparisons | `deepseek-r1:8b` | `--model` |
| Personal query planner | `qwen3.5:4b` | `--planner-model` |
| Personal embeddings | `nomic-embed-text` | `--embedding-model` |
| Direct enumeration | `qwen3.5:4b` | `--model` |
| Enumeration routed through `ask` or `chat` | `qwen3.5:4b` | `--enumeration-model` |
| Warning chatbot answers | `deepseek-r1:8b` | `--model` |
| Warning follow-up rewriting | `qwen3.5:4b` | `--rewrite-model` |

## Personal document catalogue and querying (phases 1-5)

`document_library.py` manages a local, versioned document catalogue. It is
separate from the bundled warning chatbot and its Chroma index.

### Keeping personal material out of Git

The `.gitignore` excludes:

- Private-data folders, backups, exports, logs, and databases.
- Common document and image formats.
- Structured JSON/CSV exports.
- Credentials, local editor settings, and Python environments.

Source code, `requirements.txt`, `logging.json`, and the bundled
`data/mg-zs-warning-messages.html` remain eligible for version control.

Before committing:

1. Put personal notes in `private/`, `personal/`, or `references/`, regardless of
   format. Those folder names are ignored at any directory level.
2. Check `git status` and the staged diff. Arbitrary filenames and Markdown notes
   elsewhere are not automatically recognized as private.
3. Review new fixtures before adding narrow ignore exceptions. Do not broadly
   unignore private storage.
4. Keep `logging.json` and `.env.example` free of secrets and personal paths.

**Ignore rules are not access controls or encryption.** They do not protect
already tracked files, and `git add -f` bypasses them.

### Import and inspect documents

Ingestion and extraction do not call Ollama.

```bash
.venv/bin/python document_library.py ingest /path/to/lease.pdf /path/to/receipt.docx /path/to/notes.txt
.venv/bin/python document_library.py ingest /path/to/documents-folder
.venv/bin/python document_library.py list
.venv/bin/python document_library.py show DOCUMENT_ID
.venv/bin/python document_library.py versions DOCUMENT_ID
.venv/bin/python document_library.py show DOCUMENT_ID --version VERSION_ID
.venv/bin/python document_library.py export DOCUMENT_ID /path/to/new-original-copy.pdf
```

Command behavior:

- `list`, `show`, and `versions` return JSON.
- `show` includes extracted text and provenance.
- `export` writes the retained original bytes. It refuses to overwrite a file.
- Folder ingestion is non-recursive. It attempts every immediate file except
  macOS `.DS_Store` and `._*` metadata.
- Unsupported files produce errors rather than being silently skipped.
- Batch ingestion continues after expected per-file errors. It exits nonzero
  if any file fails.

The default database is `data/document_library/catalogue.sqlite3`, ignored by Git.
Put global options **before** the command:

```bash
.venv/bin/python document_library.py \
  --database /path/to/catalogue.sqlite3 \
  --log-config /path/to/logging.json list
```

### Index, search, and ask

After importing documents:

1. Run `index` to build keyword and vector search data.
2. Use `search` to inspect candidate passages.
3. Use `ask` for a generated answer with citations.
4. Run `index` again after importing changes.

```bash
.venv/bin/python document_library.py index
.venv/bin/python document_library.py search 'policy ZX-789'
.venv/bin/python document_library.py search 'Are pets permitted?' --document DOCUMENT_ID
.venv/bin/python document_library.py ask 'What is the monthly rent?' --document DOCUMENT_ID
.venv/bin/python document_library.py ask 'What is the deductible?' --model qwen3.5:4b
```

**Scope and output**

- Repeat `--document` to select multiple IDs.
- Without a selection, queries search all current, successfully extracted
  documents.
- Unknown IDs and selected documents without successful extraction fail. The
  query does not broaden its scope.
- `search` returns JSON passages with paths, IDs, versions, hashes, locations,
  extraction issues, and coverage.
- `ask` returns an answer, numbered citations, and source references.
- Original source files are not needed after ingestion.

**Version handling**

- Unchanged versions reuse stored vectors.
- Selected current versions must be indexed. Queries never silently use an
  older indexed version.
- A failed extraction retains the prior successful version. Source labels and
  coverage report the failed latest attempt.
- Documents with no successful version are excluded from unrestricted searches
  and counted in coverage.

**Models and rebuilds**

- `index --document DOCUMENT_ID` indexes only that selection.
- Use the same `--embedding-model` tag for indexing and querying.
- Model or configuration changes require `index --rebuild`.
- A rebuild replaces search data only, not originals or catalogue versions.
- A failed build rolls back keyword and vector changes together.
- A rebuild with a document selection leaves other documents unindexed.
- Model tags are recorded, not digests. Rebuild explicitly if you replace a
  model behind the same tag.

#### How retrieval works

| Part | Behavior |
| --- | --- |
| Storage | SQLite FTS5 keyword records and normalized embeddings commit atomically |
| Semantic search | Exact cosine scan over selected current-version vectors |
| Keyword search | Literal query tokens ranked with BM25 |
| Fusion | Reciprocal rank fusion merges and deduplicates candidates |
| Passage limit | `--limit` defaults to 6; allowed range is 1-10 |
| Scaling | Linear time and memory as passage counts grow |

Use a single writer. Index transactions can remain open during local embedding
requests. Larger libraries will need an indexed vector backend with equivalent
version-consistency guarantees.

Passage construction:

- Long segments become bounded, overlapping passages. They never cross source
  segments.
- Locations retain page/block/row/line references and character offsets.
- DOCX headings and first-table-row context are included in embedding input.
  The first row is not a verified semantic header.
- Input fits conservatively below the default embedding context. Smaller
  models may need different chunking.

Ranking preferences:

1. Exact punctuated identifiers, such as `ZX-789`.
2. Term-date evidence for date questions.
3. Complete multiword field headings whose terms all match the question,
   plus their immediate overlapping continuation. For example, `SECURITY
   DEPOSIT` retains the following amount even when a chunk boundary splits
   the heading from the value. Single generic headings do not receive this boost.
   Multi-query merging retains that continuation before preferring different
   pages; page diversity must not separate the field name from its value.
4. Passages matching at least two specific question terms and at least 60%
   of those terms. Specific terms occur in the source and appear in at most
   one quarter of scoped passages (or one passage for small scopes). Query
   wording absent from the source does not dilute coverage. This prevents
   generic headings from displacing clauses matching short topics such as
   "excessive noise" as well as more detailed questions.
   Generic question wording such as "say about" is excluded from term matching.
5. Matching field headings for questions beginning with what/which/who/where.
6. Remaining keyword and semantic candidates.

The field-heading heuristic:

- Prefers a `Supplier:` contact block over an incidental supplier mention.
- Normalizes basic plurals, such as `UTILITY` and "utilities".
- Matches regular `-es` plurals such as "dishes" to "dish" and "addresses"
  to "address".
- Removes straight or curly possessive suffixes.
- Gives uncommon heading terms more weight than repeated generic terms.
- Accounts for heading length. `LANDLORD:` beats a partial match such as
  `Landlord or Agent's Name:`.
- Gives the immediately following overlapping passage a smaller preference
  when a passage ranks, preserving nearby clause context and helping lists or
  conditions continue beyond a chunk boundary.

For address questions, a matching party heading with a street address can
exclude name-only absence notes and other parties' address fields from model
input.

These are narrow heuristics, not address extraction or semantic guarantees.
They use existing passages; no rebuild is needed. A passage limit is not a
completeness measure, and the following passage may still not contain every
related term or condition.

Broad focused questions asking for document "terms", "conditions", or
"requirements" add targeted fee-and-amount searches alongside the main query
(including an "ends before expiration" variant for termination questions).
Related overlapping chunks from termination-fee results are retained ahead of
unrelated source segments, while the broader results still favor distinct
segments. The model is also
asked to cover notice periods, duration, conditions, and exceptions where
supported, and to identify requested details that are not established by the
supplied passages. This improves discovery and makes gaps more explicit, but
does not make retrieval exhaustive. The focused answer prompt allows up to
8,000 bytes to fit more adjacent clause passages while remaining bounded.
The answer is requested as five labeled fields (fee/amount, notice period,
duration, conditions, and exceptions). If validation rejects the default
answer model for a broad terms question, the configured alternate
(`--enumeration-model`, Qwen by default) gets one attempt; failed validation
still blocks publication.

#### Focused-answer evidence and validation

Personal `ask`, `chat`, and `workspace` use DeepSeek by default. Override with
`--model qwen3.5:4b` or another installed model.

- One-shot `ask` requests are standalone.
- `chat` retains scope and a successful plan in memory.
- Empty scopes skip generation.
- Hybrid retrieval answers focused passage questions, not whole-document
  coverage. Use synthesis for summaries and comparisons.

Prompt packing:

- Evidence must fit both a UTF-8 byte budget and a character budget.
- Only passages actually supplied receive labels.
- Prompts include stable document numbers, passage labels, text, locations, and
  quality flags.
- Random catalogue IDs, hashes, and paths remain in returned provenance records,
  not model prompts.
- Different document versions receive distinct model-visible document numbers.
- Full evidence metadata still counts toward the returned-evidence character
  budget.
- Space is reserved for a corrective retry.

Focused model adapters must return findings in this form:

```json
{"status": "findings", "findings": [{"support": [1], "text": "Supported answer."}]}
```

- `support` must contain valid integer labels from the supplied passages.
- The application retains original text and provenance, then renders citations.
- Findings are whitespace-normalized so wrapped addresses stay with citations.
- The former `{citation, quote}` protocol is rejected.
- Synthesis uses its separate `{text, citations}` finding protocol.

Validation rules:

- Reject missing/unknown labels, malformed output, and truncation.
- Allow up to eight findings in focused answers and final synthesis answers.
- Limit intermediate synthesis notes to three findings.
- Allow at most one corrective retry; never publish truncated answers.
- Reject common unscoped claims that information is not recorded or provided.
  Absence must be scoped to a field, passage, or clause, or use the explicit
  insufficient-evidence status.
- Permit verbatim supported negative rules, such as "No warranty is provided",
  unless they assert document-wide absence.
- Treat conditional obligations such as "methods that are not specified must
  be preapproved" as rules, not missing-information claims. Other absence
  claims in the same finding still undergo the scope check.
- Require conflict conclusions to cite all used passages and retain uncertainty
  about precedence.
- Keep named lists together where practical, rather than repeating one finding
  per item.

Coverage fields:

| Field | Meaning |
| --- | --- |
| `support_protocol=source-passages-v1` | Source-ID protocol is in use |
| `source_references_verified` | Finding labels passed validation |
| `semantic_support_verified=false` | Interpretation is not verified |
| `insufficient_evidence` | Supplied passages did not support an answer |
| `model_reasoning_responses` | Responses with extracted reasoning, including rejected attempts |

`support_quotes_verified` is no longer emitted. Valid labels do not prove
relevance, entailment, correct scope, or completeness. The absence guard is also
a wording heuristic, not a semantic checker.

#### Reasoning and retry behavior

- Ollama receives the JSON schema through the API, not repeated in prose.
- DeepSeek-R1 uses explicit reasoning extraction. Reasoning is not displayed
  and shares the output-token budget. Per-query JSON capture includes it only
  when explicitly enabled.
- Other focused models request disabled thinking.
- First requests normally use 2048 output tokens.
- Focused Ollama answers have a 180-second wall-clock deadline per model call,
  including the entire stream, not just idle reads.
- If a focused DeepSeek-R1 answer is truncated or reaches that deadline, its
  single retry uses the installed Qwen rewrite model with thinking disabled and
  2048 output tokens. It uses the same evidence, schema, and validation; this
  is not permission to publish truncated text or unchecked fallback output.
- Recovery is disclosed in the answer and `answer_model_fallback` coverage.
  Logs identify the recovery reason and model. Capture opt-in also applies to
  the fallback. If recovery fails, the operation returns an explicit error.
- Other DeepSeek validation failures retain the 4096-token corrective retry,
  or a larger configured limit.
- Other models do not receive that increase.
- Transient local server errors share the same retry allowance.
- There is no third call within focused answer generation, silent model fallback,
  or mutation of client defaults.
- Focused retrieval retains the original question when a rewrite only adds terms
  to it. Otherwise it searches both original and rewritten variants, so extra
  planner wording cannot entirely replace the original search. Existing broad
  multi-facet expansion remains unchanged.

DeepSeek can still exhaust its budget or take longer than Qwen. Earlier local
probes found that disabling thinking was unreliable; a 512-token schema probe
produced only reasoning. Qwen answered one tested bed-bug question in one call,
while DeepSeek truncated twice. These observations are not accuracy guarantees.

Restart an open workspace to pick up changed defaults. Changing the answer model
does not require re-ingestion or re-indexing.

**Always inspect important sources.** Semantic search can return unrelated
passages, and there is no calibrated relevance cutoff. Prompt rules cannot
guarantee grounding or prevent document prompt injection. Insufficient evidence
means unknown, not absent from the original. Full-corpus totals, rankings, and
professional legal/tax advice are not supported by passage answers.

### Query planning, presentation, and interactive sessions

`ask` runs a structured planner before retrieval. The plan separates:

- Operation and factual search question.
- Document scope.
- Presentation format.
- Clarification needs and requested filters.

The planner uses Qwen with thinking disabled, schema-constrained JSON, and a
bounded generation budget. `--planner-model` is independent of the answer
`--model`.

Focused responsible-party questions such as "Who is liable for damages caused
by mold?" use passage retrieval, not whole-document synthesis, even if the
planner proposes a summary. Explicit summary, overview, and exhaustive requests
retain their planned behavior. Named-section liability questions retain the
cited source-excerpt behavior described below.

```bash
# Inspect a proposal without searching or generating an answer
.venv/bin/python document_library.py plan 'What is the monthly rent? Answer as an ASCII table.' --document DOCUMENT_ID

# Choose presentation explicitly or request it in the question
.venv/bin/python document_library.py ask 'What is the monthly rent?' --document DOCUMENT_ID --format ascii_table
.venv/bin/python document_library.py ask 'What is the deductible?' --document DOCUMENT_ID --format csv

# Start an interactive personal-document session
.venv/bin/python document_library.py chat --document DOCUMENT_ID
.venv/bin/python document_library.py chat --model qwen3.5:4b

# Start the local browser interface
.venv/bin/python document_library.py web
```

The browser UI uses the same local catalogue, retrieval, planning, and synthesis
services. Overview presents optional **Add → Prepare → Ask & verify** shortcuts.
The sidebar separates Library (Documents, secondary Preparation & activity) from
Ask (Ask documents, Summarize & compare), with Settings below. On wider screens
`#sidebar-toggle` collapses it to a 64px icon rail; it starts expanded and the
state is kept in `sessionStorage` (`archive-it-sidebar-collapsed`) for the tab.
Collapsed navigation labels stay available to assistive technology and as tooltips.
Documents is a sortable table (`#document-choices` tbody) with Select, File,
Status, Format, Date Processed, Issues, and Retry columns. It defaults to File
ascending using numeric, case-insensitive collation; selecting a header toggles
direction, updates `aria-sort`, and keeps unknown dates last. Status and Format
cells are icon-only, with accessible text, and `renderDocumentLegend()`
builds the legend from the same `documentStatuses` and `documentFormats`
definitions. Status icons show their label in a CSS hover tooltip driven by
`data-tooltip` (no native `title`, which some embedded browsers delay or omit);
the tooltip text uses empty alternative text so screen readers don't repeat the
visually hidden label. Format icons use the same `data-tooltip` style. Issues contains the
processing error, limitations, current step, and
ready capabilities; multi-issue disclosures stay open across progress refreshes.
Retry is shown only for `failed`, `awaiting_processing`, and `update_pending`
rows; it selects that document and submits **Prepare selected documents**. Select
documents using the checkboxes in Documents, or use **Select all** and
**Deselect all**. Queued and failed documents can be selected for Processing;
queries require ready versions.
The selection is shared across workspaces. The
action is presented as mode buttons, with free-text questions and example prompts.
Use the scope dialog to explicitly apply document selection. Output format and
technical query settings are advanced options; model defaults live in Settings.
Document search and readiness filters do not alter selection.
Each new request clears the previous
displayed response; the question session remains open. The latest result and
the progress and cancellation controls remain visible across sections.
Results are displayed in their appropriate workspace; readiness summaries appear
on Overview and Documents. Sources expose filename, version, location, and excerpt
through `source_links`, retaining the legacy `evidence` strings. The `answer` field
provides prose without terminal-format evidence metadata; `formatted` remains
available for existing clients and advanced output formats. Search shows source
excerpts directly, one per passage, each with its own page button. For other
actions, `renderSourceLinks()` groups `source_links` by document: a previewable
PDF/image gets one **Open document viewer** button that calls
`openOriginalSource(id, firstCitedPage, version, notes)`, and the viewer's
`renderViewerCitations()` shows the notes for the current page plus the pages
that have notes. `notes` is `{kind, pages, items}`: `kind: "citations"` lists
`[label]` excerpts; `kind: "review"` (from `renderReviewedPages()` for visual
review, using the response's `page_results`) lists each page's model reading and
uncertainty. Visual review results therefore show one viewer button instead of
inline page images or per-page evidence lines.
Non-previewable documents get one expandable excerpt list.
Viewer toolbar buttons are inline SVG icons; each keeps an `aria-label` and a
matching `data-tooltip` that also appears on keyboard focus
(`data-tooltip-align` and `data-tooltip-position` keep edge tooltips inside the
dialog).
All UI buttons share the inline SVG sprite in `document_web_icons.py`. Static
markup uses `{{icon:NAME}}` tokens expanded by `render_icons()` when `PAGE` and
`LOGIN_PAGE` are built (an unknown name raises `KeyError`); scripts use
`iconNode()`, `setButtonIcon()`, `addIconButton()`, and `accessButton()`. Buttons
with a standard icon are icon-only (`.icon-button`) and must carry a matching
`aria-label` and `data-tooltip`; navigation, mode tabs, the `#submit` button
(labelled per mode by `updateActionPresentation()`), and domain-specific actions
keep a visible label beside the icon. In `#question`, a `keydown` handler sends
Enter (without Shift and outside IME composition) through
`form.requestSubmit(submitButton)` so the submit handler sees the same
`event.submitter`; when `#submit` is disabled it copies the readiness message to
the status line instead. Disabled buttons with tooltips use
muted colours rather than opacity, so their tooltips stay readable. The icon
audit in `tests/test_document_web.py` checks the static `PAGE` and `LOGIN_PAGE`
markup: every referenced icon must exist, and icon-only buttons need a tooltip
matching their `aria-label`. Script-built buttons get both from the helpers above.
Source buttons open the original-page viewer without modifying query scope, and
reject a changed version or out-of-range cited page.
While a request is active, the activity panel shows an indicator, elapsed time,
the current reported step, and up to four earlier updates. The elapsed timer starts
immediately and continues while cancellation is pending; after a reconnect it
resumes once the server reports the running request's elapsed time. These are actual
events, not a percentage or an estimated time to completion; earlier updates do
not imply those stages succeeded. A retry is reported when an incomplete or
invalid model response is retried. Visual review reports the page being rendered
or reviewed. The server retains the latest 20 distinct updates only while the
request is active, so a reconnecting tab can recover recent progress.

Experimental **Prepare notes** extracts quote-backed candidate facts from up to
four selected documents using the selected local model. The action has a time
budget and can reuse validated preparation checkpoints. Notes and embeddings are
published only after all batches complete and the current document version is
rechecked. The stored profile includes generation and embedding model digests.
Changing the document, model settings, or installed model invalidates reuse.
Use the full Processing workflow to publish readiness before queries. The
individual **Index selected documents** and **Prepare notes** actions remain
maintenance steps; they do not publish readiness by themselves. For **Ask a question**, **Use prepared notes** is offered only when all selected
documents have saved notes for the configured preparation model, and is enabled
by default when available. It selects candidate original passages alongside
normal hybrid search; preparation and answer models are independent. If the
stored notes are stale, the request falls back to focused search and reports
that fallback. Exact quotes establish provenance, not semantic correctness or
complete coverage. Broad inventory requests use full-document review instead;
prepared notes do not replace that review or establish exhaustive results.

On macOS, **Choose files** opens a native multi-file chooser; **Choose a folder**
opens a native folder chooser, saves the selection, then discovers its files.
macOS may request Automation permission. File selection accepts at most 100
files, reports individual queue failures explicitly, and never parses files.
Cancellation adds nothing. Manual path entry and folder management remain under
Advanced.
The browser can also queue an absolute local file path or save absolute local
folder paths and discover their immediate files. Import and discovery record
file size/modification-time stamps without extraction. Processing invokes the
existing content-hash/version-aware ingestion to extract or reuse content.
Individually imported files are refreshed during selected or repository processing.
Subfolders are not scanned, and removing a folder does not delete its files or
catalogue entries. The status list shows saved current-version indexes and
notes for the saved preparation model; the actual processing operation checks whether
they are compatible and valid. It does not detect file changes between refreshes.

The browser's **Prepare entire library** button first discovers saved-folder files,
then prepares the entire catalogue. **Prepare selected documents** prepares only
the selection, including files outside saved folders. Each document goes through
extraction/OCR, indexing, page-image preparation for PDF/images, optional notes,
and publication. Completed page images and note checkpoints survive cancellation;
unchanged content reuses extraction and compatible indexes/notes. Its 30–7,200
second note-preparation budget applies per document, not to OCR/rendering/indexing.
Failures are recorded per document and do not stop the rest. Medical models may
be explicitly selected for text answers but cannot generate or use prepared
notes. Preparation has its own non-medical model default.

`document_processing.py` stores durable stage state, per-version readiness
publications tied to the embedding/index profile, page counts, and PNG previews.
Readiness distinguishes text and visual capabilities. Notes are optional:
failure yields **Ready with limitations** when mandatory preparation succeeded.
An image without OCR text may support visual review only. Browser ingestion explicitly
allows validated PDF/images without extracted text under a distinct extractor
profile; CLI ingestion retains its default no-text rejection.
Interrupted jobs return to **Awaiting processing** when the web app starts. A changed discovered source
is **Update pending**; previous originals/publications are retained but are not
silently used for new queries. No background file watcher is installed.

The always-visible **Archive readiness** summary counts catalogue states and
text/visual capabilities. Status icons are check, warning, refresh (processing),
pencil (update found), hourglass, and failure. Document table cells show them
icon-only with a legend; Processing rows use labeled badges. Processing animation
respects reduced-motion preferences. Active processing/reconnected requests refresh
saved status along with progress. Stale options responses cannot overwrite a newer
refresh.
`web_processing.completed_at` records the last successful publication in UTC and
is displayed in the browser's local time. It survives restarts, pending updates,
index invalidation, and interruption. The nullable column is migrated on startup;
legacy completion times remain unknown, and no readiness expiration is introduced.

Browser questions are gated before session/model execution. Unready selections
receive HTTP 409 with `outcome=needs_processing`, per-document details, and
`next_action=processing`. UI controls allow opening Processing, explicitly
restricting the current selection to ready documents, or switching a supported
image to Visual review. Queries do not invoke ingestion, OCR, indexing, or
general note preparation. Web visual questions load cached page images instead
of rendering original PDFs. Manual page preview remains available independently
and may render a not-yet-prepared page. Completed answers include document-version
coverage and are rejected if versions changed during execution.

**Rebuild the search index** explicitly invalidates all web readiness publications
before rebuilding. Reprocess all affected documents to restore readiness; there
is no automatic query-time repair. **Settings → Processing & AI profiles** persists
validated JSON in `processing_configuration`, using optimistic revision checks.
`document_processing_profiles` stores explicit overrides; otherwise configurable
filename keywords suggest a profile. Existing model/index defaults are migrated;
new archives use non-thinking `qwen3.5:4b` and `nomic-embed-text`.
Browser actions send `model=auto` and resolve task-specific settings. CLI defaults
are unchanged. Automatic actions check required local
models and report setup errors without downloading or substituting models.
Processing checks model dependencies only for text-capable documents; optional
note-model failures publish limitations rather than discarding indexed text.
**Check installed models** in Settings reports local
availability for planning/preparation (`qwen3.5:4b`), embeddings
(`nomic-embed-text`), general text answers, medical opt-in, and vision candidates.
OCR is Tesseract-based; arithmetic uses code. **Qualify installed vision models**
runs a separate 17-case mixed-document/blank-image benchmark using the configured
vision model and settings. The default qualification accuracy is 100%; qualification
is bound to settings and model digest in `processing_vision_qualification`.
The legacy CLI's 7/10 invoice-only benchmark does not qualify browser settings.
No model is downloaded or
specialized medical model selected automatically. Installation is not evidence
of suitability for arbitrary documents.

#### Configurable browser preparation

- Model factories receive per-request configuration, never modify shared Ollama,
  and leave unconfigured CLI callers on their existing defaults.
- Task settings cover thinking, sampling, context/output and deadlines. Focused
  generation retries share a deadline and request cap; configured retries never
  silently extend output budgets. Planning/retrieval have separate request limits.
- UTF-8 byte caps conservatively bound text input tokens with message/retry reserves.
  Chunking preserves source offsets and limits embedding input, including headers.
  Focused answering can shorten a retrieved passage without changing the index;
  returned offsets, coverage counters and browser warnings disclose the reduced scope.
  Oversized prepared-note embedding text is rejected explicitly, not truncated.
- PDF extraction uses native layout text. OCR language/PSM/DPI and quality-affecting
  settings enter extractor identities; worker deadlines do not change the identity.
  OCR subprocesses checkpoint each completed page in `extraction_page_cache`.
  Cancellation stops only their own process group. TIFF frames process sequentially.
- `web_publications.settings_profile` binds readiness to dependent configuration.
  Numeric settings normalize before fingerprinting so browser JSON serialization
  does not invalidate preparation merely by converting `1.0` to `1`.
  Answer-only edits retain readiness. Source extraction/index/note caches remain
  preserved when preparation becomes stale; explicit index rebuild is still required.
- `prepared_structured` stores immutable-version, configuration-bound candidates.
  Financial parsing supports explicit delimited/aligned columns, configurable
  aliases/locales and exact decimal reconciliation including running balances.
  Unsupported lines, unreadable fields and mismatches remain visible. Legal
  inventories are source passages, not exhaustive legal interpretations.
- Preparation exposes candidate adoption, typed fact entry/review and previewed
  calculations via the existing fact engine. Human confirmation is never inferred
  from a model or a successful reconciliation.
- Table extraction uses native PDF layout and preserved OCR spacing. Docling remains
  unevaluated at runtime and is not a new dependency. Complex layouts, uncertain
  scans and semantic correctness still need human review.

To run the synthetic held-out check against an installed model:

```bash
PREPARED_NOTES_LIVE_MODEL=qwen3.5:4b .venv/bin/python -m pytest -q -s \
  tests/test_document_prepared.py::test_live_prepared_notes_held_out_cases
```

Failures count against its 70% threshold. It reports preparation time, per-query
latency and citation checks for both note-assisted and baseline focused answers.
Its short synthetic documents do not establish accuracy or a speedup for longer
or partially extracted documents. In an initial run Qwen passed 11 of 13 cases
on both paths with similar query times; DeepSeek timed out during a separate
90-second preparation pilot. Neither outcome qualifies other model versions.
HTTP connections are handled independently and closed after each response, so
idle browser connections and long model queries do not block page loading in
another browser. Idle connections time out after 30 seconds. Queries remain
serialized to protect the shared session; an overlapping query receives HTTP
409 with a message to retry after the active query finishes. Client disconnects
are logged without a server traceback and do not cancel an already running model request.
The browser retains the request identifier in session storage, so the same tab
can reconnect to progress and cancel the request after a disconnect or reload.
If the request finishes while disconnected, its response is unavailable; a
rerun of an identical synthesis can reuse validated checkpoints.
Explicit summaries and comparisons expose a 30–7,200 second per-invocation
budget (default 600). The browser displays the current synthesis stage, batch,
model-call count and reused checkpoints while work runs. A rerun with the same
request and model can reuse completed checkpoints with a fresh budget.
**Cancel request** explicitly signals the active browser request. Visual and
bounded asynchronous model calls are interrupted; synchronous calls finish
before cancellation takes effect. The query remains busy until it stops, no
cancelled answer is published, and its conversation session is discarded.
Closing a model connection does not guarantee Ollama has stopped server-side
generation. Indexing already committed before cancellation remains committed.
**Reset fields** restores the form defaults but preserves the previous result
and conversation; it is unavailable while a request is running.
Response text and coverage details wrap within the result area, including long
source paths. Index documents before searching or asking. The web server binds only to
`127.0.0.1`, rejects cross-origin requests, and provides no upload or remote
access endpoint. The public root is a dedicated login page; the app, metadata,
previews, queries, and cancellation routes require an authenticated account.
The browser keeps an opaque bearer token in origin-scoped session storage,
not a password, URL parameter, or port-insensitive cookie. Preview images are
fetched with authentication and displayed through local blob URLs.

First startup creates the initial `archive` Administrator password through hidden-answer macOS dialogs or secure
interactive terminal input elsewhere, before binding the server. Cancelled,
noninteractive, or echoed setup fails closed. Accounts, roles, and salted
PBKDF2-SHA256 verifiers (600,000 iterations) are stored in
`<database filename>.web-auth.json` beside the catalogue. POSIX files must be
owner-only regular files; symlinks and invalid data are rejected. Updates are
atomic, and legacy single-password files migrate without changing credentials.
Successful credentials are fingerprint-cached in memory; uncached attempts
are throttled. Sessions expire after 30 idle minutes or eight hours, and logout,
password resets, and account changes revoke the affected sessions.

Administrators manage users and custom roles in **People & roles**. The initial
roles are Administrator, Library manager, Researcher, and Reader. All roles can
read the shared archive; action permissions are enforced at the API before any
document action starts. Only Administrators manage access, their role cannot be
edited, and at least one enabled Administrator must remain. Conversation state,
progress, and cancellation are scoped to the requesting user.

Use the sidebar to change your password or sign out; Administrators reset other
users' passwords in the UI. For lost Administrator credentials, stop the server,
remove only the account file, and restart. This resets all users and roles.
Never pass passwords on the command line. Manual file imports require the import
permission but can use standalone absolute paths without a saved parent folder.

These controls affect Archive It only. They do not change OS logins, Ollama
settings or model availability, other applications, firewall rules, or sync and
backup configuration. Document processing and Ollama inference still use shared
CPU, memory, and GPU resources; simultaneous workloads can slow each other down.

### Visual review

Select one PDF or single-frame image and open **Visual review** to preview its
stored original immediately, without a qualified model or a review request.
The preview loads one page at a time; its page controls do not change the pages
selected for model review. Preview errors are shown in the page preview area.
Select the image to open a resizable panel that fits the whole page. Navigate
pages within the panel, zoom with the icon buttons, and pan by dragging, scrolling, or
using the arrow buttons; close the panel with the close (×) button or Escape. Each new page
returns to fit-to-panel zoom. Resize using the corner or the size buttons.

Install one or more local models with `ollama pull gemma3:4b`,
`ollama pull qwen3.5:4b`, or `ollama pull qwen3-vl:8b-instruct`, and run
`.venv/bin/python document_library.py qualify-vision`. The command evaluates
installed candidates in that order and selects the first scoring at least
7/10; otherwise it exits unsuccessfully and visual review remains unavailable.
Each point requires the exact amount alone, with two decimal places, for a
labeled line-total question on one of two synthetic invoices. Invalid model
answers count as incorrect. The selection is stored in the catalogue with the
model digest and benchmark version; re-run qualification if the model changes.
This limited benchmark does not measure overall document accuracy or validate
the answer to a broad request such as listing all charges.

Choose **Visual review**, one document, a question and distinct pages (images
use page 1). The editable page field defaults to the full range, such as `1-53`;
enter individual pages and ranges separated by commas to narrow it. The browser
shows the total page count, obtained from the stored original rather than the
current source path. Up to 1,000 pages can be selected. Reviewing many pages may
take a long time, and answers are produced separately for each page rather than
synthesized across pages. The response adds `page_results` with each page's
answer and uncertainty and no longer embeds page images; the browser shows one
**Open document viewer** button, and the viewer loads the stored version's page
images on demand from `/api/visual-preview`.
The application reads and verifies the selected catalogue version's original
bytes; it does not depend on the source file still existing or on OCR retrieval.
PDF and single-frame image formats are supported, subject to pixel and 8 MiB
per rendered page limits. Pages are rendered and reviewed individually, with a
180-second model deadline per page. A failed page fails the review without
publishing partial answers. Missing models, invalid pages, unreadable sources,
timeouts and incomplete model responses fail explicitly.

Page references identify images, not verified quotations. Vision answers and
transcribed values are model interpretations and may be incorrect; inspect the
pages in the document viewer. Only selected pages are reviewed and no complete-document or
semantic verification is claimed. Visual review does not change the stored
extraction or index and does not record prompts or responses in application
logs.

| Request | Handling |
| --- | --- |
| Find passages, explain, or extract a value | Focused retrieval |
| Summarize, compare, or explicitly enumerate | Whole-extraction pipeline |
| Supported calculation | Reviewed-fact proposal; explicit approval required |
| Grouped ranking or professional advice | Unsupported |
| Passage date/tag/party/historical-version filter | Stop with guidance to select documents explicitly |
| Undefined category or ambiguous document | Request clarification |

Reviewed date facts separately support inclusive date bounds. A request such as
"component with the most warnings" remains aggregation even when formatted as
a table. Enumeration does not add component classifications or calculations.

Planner safeguards:

- Validate JSON, fields, operations, scope, IDs, sizes, and completion status.
- Accept multiline JSON and harmless search-question wrapping.
- Never fall back to a broader query after invalid output.
- Send only the latest question, permitted IDs/filenames, and prior successful
  plan. Do not send document contents or answer text.
- Require fewer selected documents if the planning prompt exceeds its budget.

A valid plan can still misinterpret intent. Inspect `plan` for complex requests.

#### Presentation

Use `prose`, `list`, `ascii_table`, or `csv`. `--format` overrides the proposed
format.

- Formatting is deterministic, not another model task.
- Tables and CSV use Type/Content rows for answers, sources, and coverage.
- They do not invent domain-specific columns or typed facts.
- ASCII tables escape non-ASCII characters and wrap rows.
- CSV quotes values and guards leading spreadsheet formulas.
- Citations and quality information remain attached.

#### Chat commands and follow-ups

| Command | Effect |
| --- | --- |
| `/select ID [ID ...]` | Select documents and clear prior context |
| `/all` | Restore all current successful documents and clear context |
| `/scope` | Show selected IDs; `null` means all |
| `/reset` | Clear context but keep document selection |
| `exit`, `quit`, Ctrl+D, Ctrl+C | End the session |

- Successful scope selections persist for follow-ups.
- References use prior search intent, not prior answers as evidence.
- Unrelated questions should not inherit the prior topic.
- A format-only follow-up re-renders the cached result without retrieval or
  answer generation. It first checks scope, versions, and ingestion status.
- Changed documents require a fresh question.
- Failed or unsupported turns do not replace successful context.
- To resolve ambiguity, use `/select` and restate the question. Clarification
  replies are not stored as a separate dialogue.
- Sessions do not persist between processes.

The direct `search` command bypasses planning and answer generation.
Programmatically, `DocumentSearch.ask` is the focused API; `QuerySession` is the
planned conversational interface.

### Whole-document summaries and comparisons (step 4)

These operations read **all stored extracted text** for selected current
versions. They do not re-read originals or certify extraction completeness.

| Operation | Required scope |
| --- | --- |
| Summary | 1-4 explicitly selected documents |
| Comparison | 2-4 distinct, explicitly selected documents |

No search index or embeddings are required.

```bash
# Direct operations bypass model intent classification
.venv/bin/python document_library.py summarize 'Summarize obligations and deadlines.' --document DOCUMENT_ID --model qwen3.5:4b
.venv/bin/python document_library.py compare 'Compare rent, exceptions, and pet obligations.' --document FIRST_ID --document SECOND_ID --model qwen3.5:4b --format ascii_table

# The planner also routes these operations through ask and chat
.venv/bin/python document_library.py ask 'Summarize the entire lease.' --document DOCUMENT_ID --model qwen3.5:4b
.venv/bin/python document_library.py chat --document FIRST_ID --document SECOND_ID --model qwen3.5:4b
```

DeepSeek is the default. Qwen is a locally tested alternative. DeepSeek reasoning
is extracted and counted, not displayed or logged. Other models request disabled
thinking, which they may not honor.

#### Processing steps

1. Split extracted segments into non-overlapping UTF-8-bounded passages.
   Preserve every character and exact source offsets.
2. For a summary that fits the final prompt, generate directly from the original
   passages. Do not create intermediate notes.
3. For larger summaries and all comparisons, read every passage into cited notes.
4. Reduce notes per document when needed, then generate the final answer.
5. Validate output and confirm that source versions have not changed.

Limits and coverage:

| Setting or field | Value or behavior |
| --- | --- |
| Prompt limit | 6,000 UTF-8 bytes |
| Corrective-retry reserve | 640 bytes |
| Input batches | At most 128 |
| Reduction levels | At most 8 |
| Invocation budget | 600 seconds or 80 actual calls, including retries |
| `synthesis_strategy` | `direct`, `hierarchical`, or `inventory` |
| `input_batches` | Source partitions, not model-call count |

- Oversized or non-shrinking notes fail with guidance to narrow the request.
- Direct summaries skip input-note calls. They may use two calls after a rejected
  response, or zero when reusing a checkpoint.
- No source text is sampled or truncated to enable the direct path.
- Batches with no relevant evidence are excluded from reduction and tracked.
- A document with no findings is still reported with reviewed references and
  uncertainty. It is not silently dropped from comparisons.
- If no document has findings, reduction and final calls are skipped.

#### Budgets, progress, and resuming

For summaries of a named section, quote its heading, for example
`What are the main points in the addendum 'Electric Vehicle Charging Stations'?`
The UI, planned queries, and direct summary commands resolve that heading before
packing evidence. Contents listings are excluded; continuation/signature pages
remain in scope until the next document heading. Select exactly one document.
Missing or ambiguous headings fail explicitly instead of falling back to a
whole-document summary. Coverage reports `summary_scope=named_section`,
`all_scoped_text_processed=true`, and `all_extracted_text_processed=false`.
Heading recognition depends on extracted structure; it does not prove that the
original document's section boundaries were preserved perfectly.

Questions about requirements, rules, instructions, or stated liabilities in a
named section return the scoped extracted text verbatim, with source citations,
rather than a model summary. Signature blocks are excluded so relevant clauses
remain visible without unrelated signer details.

Override direct-command budgets when needed:

```bash
.venv/bin/python document_library.py summarize 'Summarize the rent terms.' --document DOCUMENT_ID --model qwen3.5:4b --max-seconds 600 --max-calls 80
```

- Call budgets are checked before each request. Ollama synthesis requests also
  have a cancellable deadline covering the entire streaming response, using the
  invocation's remaining time budget, including active reasoning/token streams.
  Deadline cancellation closes the request's private clients without modifying
  shared clients. Non-Ollama runnables are checked between calls and on return;
  their synchronous execution cannot be interrupted by this deadline.
- Budget failures publish no partial answer.
- Progress goes to the application log. Workspace heartbeats also use stderr,
  leaving direct-command prose/CSV output clean.
- Progress includes stage, batches, elapsed time, calls, and reused checkpoints.
- Input ETA excludes reduction/final work. It is omitted when reuse makes it
  misleading.

For Ollama clients, validated input, reduction, and final results are saved
individually in `synthesis_checkpoints`.

To resume:

1. Rerun the identical request with the same model configuration.
2. Completed calls reuse validated checkpoints.
3. The new invocation gets a fresh budget.
4. Use `--no-resume`, or select **Start from scratch** for an explicit browser
   summary or comparison, after replacing model contents behind the same tag.
   This bypasses checkpoint reads and writes without deleting existing data.

Checkpoint rules:

- Failed and cancelled calls are never cached.
- Eligible input and reduction JSON, schema, and size failures are split into
  smaller batches. Reduction can also split a single note at finding boundaries.
  Split decisions and validated child checkpoints are reused on resume; a
  finding that cannot validate fails rather than weakening citation checks.
- Legacy checkpoints that do not meet current finding-size or citation limits
  are regenerated instead of reused.
- Note findings have a 1,200-character hard limit and a 350-character prompt
  target; the complete rendered note remains limited to 1,800 characters.
- If summary reduction reproduces the same notes and the final prompt still
  requires multiple batches, the notes are summarized in separate sections.
  Every section must validate, and the combined answer must fit the answer
  limit; otherwise the request fails without publishing a partial answer.
  Comparisons fail explicitly rather than producing separate comparisons that
  may omit cross-document relationships.
- Transient service errors have a separate, bounded retry from schema
  corrections; all calls still count against the time and call budgets.
- Reuse requires matching requests, versions, hashes, ingestion status, prompts,
  schemas, allowed citations, and model configuration/endpoint.
- Non-Ollama runnables do not persist checkpoints: they lack reliable identity.
- Malformed checkpoints fail explicitly.
- Historical checkpoints remain stored as **unencrypted sensitive text**.

#### Validation and failure handling

- Outputs use schema-constrained findings and integer citation IDs.
- Reject truncation, excessive size, missing citations, and out-of-batch labels.
- Final answers must cite every selected document.
- Returned citations resolve to original passages, not just generated notes.
- Model-facing synthesis evidence omits location counters to avoid confusing
  line/page/offset numbers with citation IDs. Original evidence retains complete
  locations for source inspection. Findings select citation labels before text;
  prompts explicitly preserve conflicts and document-precedence uncertainty.
- Intermediate notes carry separate text and citation arrays. Inline citation
  markers in model finding text remain invalid. The summary schema excludes
  square brackets from finding text so citation markers cannot be generated there;
  citations belong in the separate numeric array.
- A `no_relevant_evidence` batch preserves reviewed references without asserting
  absence from the original.
- Invalid output gets one corrective retry using fixed diagnostics, not echoed
  rejected text. Finding-count and missing-citation violations include numeric
  diagnostics and instructions to consolidate supported findings without inventing citations.
- After a second JSON, schema, or missing-citation failure in summary/comparison input
  notes, multi-passage batches split in half and each half is validated separately.
  Truncated multi-passage input batches split immediately instead of spending a
  second request on the same input with an increased token allowance.
  Splitting stops at a single passage and remains subject to the existing call/time
  budgets. Invalid single-passage results, reductions, and final answers fail
  explicitly. Failed generations are not cached; validated sub-batches can resume.
- DeepSeek validation retries on single-passage input, reductions, and final
  answers use at least 4096 output tokens (without reducing a larger configured
  budget). Multi-passage input retries keep the original allowance and split on
  truncation. All retries remain subject to the invocation deadline.
- Dates are checked against each finding's cited passages. Full and abbreviated
  month names and unambiguous numeric dates are normalized. Ambiguous slash
  dates retain their numeric notation; locale and two-digit centuries are not
  inferred. Summary prompts require original date notation. Corrective requests
  recheck both dates and citations rather than assuming the date is correct.
- HTTP 500/502/503/504 and in-stream status `-1` errors share the same retry
  allowance. Other service errors stop immediately.
- Service retries keep the original prompt. Logs include status/stage, not
  server error text.
- Source changes invalidate the result.
- Failed requests do not replace successful chat context.
- Format-only follow-ups reuse results with version checks.

#### Optional local MedGemma model

`document_library.py install-medical-model --accept-terms` downloads the fixed
community Ollama tag `dcarrascosa/medgemma-1.5-4b-it:Q4_K_M` after explicit
acceptance of the [HAI-DEF terms](https://developers.google.com/health-ai-developer-foundations/terms).
The upstream model is Google's MedGemma 1.5 4B instruction-tuned model; Google
does not publish this Ollama conversion. No document text is sent during download.
The reviewed manifest digest is
`b90601f010eca1fcebd05d046f969cee6cfb08c0e99cafd14d081f3d92f9700b`
(approximately 3.3 GB). A missing model or changed digest stops medical client
creation with an actionable error, never a silent replacement or download.
The pin identifies the reviewed artifact, not a guarantee of clinical safety.

Choose the exact tag with `--model` in CLI/workspace or in the browser model
selector. Selection is explicit, not filename-based. MedGemma uses the existing
loopback service with proxies disabled, 8192 context tokens, 2048 output tokens,
thinking disabled and `keep_alive=0` to unload after each generation. Other
model defaults are unchanged. Medical ask/chat planning verifies that the
planner, answer and embedding clients use the loopback service and rejects
cloud-backed aliases using Ollama model metadata. Enumeration in a medical
session uses MedGemma; the broad-terms alternate-answer fallback is disabled.
No model history is supplied as evidence.

Focused, summary, comparison and enumeration prompts carry medical document
guidance. The guidance is included when measuring prompt/batch budgets and in
synthesis checkpoint keys. It requires original values, units, inequalities,
reference ranges, report flags, specimen/collection dates and uncertainty; it
prohibits invented fields, diagnoses, treatment recommendations and calculated
clinical values. Existing citation/schema validation remains in place. This is
prompt guidance, not deterministic validation of medical facts. Coverage marks
`medical_review=true` and `clinical_accuracy_verified=false`; rendered formats
include a clinician-review notice. Only extracted text/OCR is passed to MedGemma,
not original PDFs or images. Structured lab-result schema validation and
clinical evaluation remain future work.

All query models remain local by default. This integration does not modify
global Ollama cloud settings or firewall rules; disable cloud features in the
server configuration and enforce network egress restrictions for stronger
isolation. Model installation requires internet access. Catalogue storage,
historical versions and backups remain unencrypted by the application.

Coverage reports processed segments/characters, versions, quality, OCR status,
latest ingestion status, actual calls, and reasoning-response counts.

An opt-in regression checks the synthetic manual-workspace summary for amounts,
utilities, lease dates, and one-call direct processing:

```bash
RUN_OLLAMA_TESTS=1 .venv/bin/python -m pytest tests/test_document_synthesis.py \
  -k live_deepseek_manual_lease_summary -v
```

**Processing every extracted passage is not a verified or exhaustive summary.**
Notes can omit or misinterpret details. Comparisons must preserve conflicts and
uncertainty, not assume precedence. This pipeline adds no verified calculations,
automatic revision pairing, exhaustive inventories, or domain classifications.
The separate warning chatbot is unchanged.

### Explicit enumeration (step 5)

Use the **Review matching items across documents** action, or ask a broad
category question such as "What costs are mentioned in this lease?", for a
full-text inventory. Requests such as "list every amenity" or "enumerate the
stated renewal conditions" also use enumeration.

```bash
.venv/bin/python document_library.py enumerate 'List every amenity in the lease.' --document DOCUMENT_ID
.venv/bin/python document_library.py ask 'List every renewal condition in the lease.' --document DOCUMENT_ID
```

- Select up to the configured preparation document limit (four by default).
- Enumeration reads all stored extracted text, not top-k search results.
- No search index is required.
- Broad cost wording is expanded using the archive's configured `cost_terms`.
- Time, model-call, batch, and selected-document limits come from Processing &
  AI profiles. An identical request can resume validated checkpoints; changing
  the wording creates a separate review.
- Candidate items remain separate; they are not reduced into a summary.
- Direct `enumerate` uses Qwen unless `--model` overrides it.
- In `ask`/`chat`, use `--enumeration-model` independently of the answer model.
- There is no silent model substitution.

Routing guards send broad cost/fee/charge/expense/obligation questions and
explicit "list/enumerate all/every/each" item requests to enumeration. Literal
requests for matching passages, files, or documents remain search requests.
After those guards, an enumeration, focused-search, or summary plan whose
question explicitly asks for pre- and post-operation/surgery activities in order
is rerouted to the structured `timeline` operation. With documents explicitly
selected, a request matching only the activity topic and numbering instructions
routes directly without model planning. Additional document-scope qualifiers
still go through normal planning and filter checks. The timeline extracts one
activity per validated quote, attaches the closest preceding phase/timing
heading to each quote, requires source quotes for its phase and stated timing,
then sorts comparable relative timings and numbers each phase independently.
This keeps a later heading in the same passage from assigning its timing to
earlier activities; relative "prior to" timings sort before surgery.
Timeline extraction uses the configurable preparation-task temperature, rather
than answer-task sampling, so repeated structured activity requests are
reproducible at the default temperature of zero.
The model returns one label and quote per activity; validation locates that
quote in its source and adds phase/timing context from the same document
version. Explicit phase evidence in the activity passage takes precedence over
stale carried context. Table-of-contents passages, routine recovery monitoring
and equipment, and duplicate activities with equivalent relative timing are
excluded or merged. Whitespace-only differences are matched back to exact
source text only when the match is unique. Quote provenance and stated timing
are checked; semantic relevance beyond those narrow exclusions and completeness
are not.
Unclear timings are labeled and retain source order; sequence numbers are display
numbers, not document facts. Explicit recurrence frequencies such as "every hour"
or "twice daily" are retained as schedule details even though they are not
comparable to a single before/after-surgery offset. For scheduled-only requests,
a single clear timed action omitted by the model or returned without its timing can be
recovered from its exact source quote and validated normally. Stale structured
activity checkpoints rejected by current timing or phase validation are
regenerated. Activity review does not checkpoint empty batches.
Invalid passages are retried as smaller passage or quote-option batches; a
single quote that remains invalid is marked as unvalidated rather than counted
as evidence of absence. Other ordered requests are routed to `summarize`:
an enumeration or focused-search plan whose question asks for order
(`ORDERED_REQUEST` in `document_query.py`: chronological, "in (the) order" but
not "in order to", "in sequence", "include sequence", "sequence number(s)",
sequential, timeline, step-by-step, steps) is rerouted to `summarize` with the
original question, unless it also names a broad cost/obligation category. The log line is
"Ordered or step-by-step request routed to whole-document summary". Reason: a
local diagnosis of a 62,955-character patient guide found that every one of 25
item-review batches returned `no_relevant_evidence` for a chronological
activities request, while a summary of the same text produced an ordered answer.
Structured activity review uses the Answer task model with thinking disabled.

An explicit per-quiz request for total questions, math-related questions, and
generic prescription drug names uses `quiz_report`, not passage retrieval.
It requires selected documents and recognizes numbered quiz-review exports
with choice and correct-answer markers. The question count is reconciled
against the numbered markers. Stems with calculation or conversion cues are
classified by the Preparation model with thinking off; missing stems are
marked unclear. The model does not supply drug names. Drug names are matched
as written against the bundled US FDA Orange Book and Purple Book vocabulary
(prescription ingredients and proper biologic names; ingredients listed as OTC
are excluded). Salt-free matches require the quiz to explicitly identify the
short name as generic. The reference does not infer a generic
name from a brand or establish clinical context. Rebuild the public vocabulary
with `python scripts/build_quiz_drug_reference.py`; queries perform no reference
downloads. Neither math classification nor the completeness of partially
extracted PDFs is verified.

When an enumeration finds no items, the answer names the source file (coverage
`documents[].filename`; older saved runs fall back to the document ID). The
browser shows **Summarize instead** when `coverage.operation` is `enumerate`
and `inventory_item_count` is 0; it reselects the same documents, opens
Summarize & compare and submits the same question.

Focused answers, syntheses and visual reviews report `model`, `thinking`
(`on`, `off` or `model default`) and `thinking_rule` in coverage; the browser
shows them under each result. Enumeration always sends `think=false`;
summaries and comparisons enable thinking only for `deepseek-r1`; focused
answers use the Answer task setting, and a recovery answer reports the recovery
model with thinking off.

#### Amenity-specific checks

A candidate must have a cited sentence that names it and explicitly states
access, availability, or provision as an amenity.

- Hypothetical, conditional-only, or prohibited mentions do not establish access.
- Explicit optional or paid offers retain their conditions.
- "All or part" of a facility group becomes an ambiguous group, not a list of
  every possible member.
- Other categories do not receive this narrow relevance gate.

Items merge only within a document version when names, conditions, assessments,
and uncertainty match after basic case/whitespace/trailing-period normalization.
Different conditions, documents, or versions stay separate.

#### Output and limits

- Terminal output uses compact bullets, filename/page references, and one
  coverage warning.
- API results retain full provenance.
- Each input batch allows up to 16 cited items.
- Time, call, and output limits fail explicitly; items are not dropped to fit.
- Truncated output is discarded and the passage batch splits recursively.
- If one passage still truncates, the request fails.
- Itemized output and serialized support have a 256,000-character limit,
  separate from the 12,000-character summary limit.
- Validated Ollama calls can resume from checkpoints.
- Unexpected reasoning stops enumeration with guidance to use Qwen. Reasoning
  text is not logged.

Local DeepSeek probes produced hidden reasoning despite `think=false`, sometimes
taking minutes on CPU. A bounded 512-token probe produced no final answer.
Enumeration therefore retains its disabled-thinking guard rather than using the
extended summary retry budget.

Run the amenity relevance regression:

```bash
RUN_OLLAMA_TESTS=1 .venv/bin/python -m pytest tests/test_document_synthesis.py -k live_enumeration -q
```

**Enumeration remains experimental.** `exhaustive` stays false even when all
extracted text was processed. Models can miss or misinterpret items; extraction
can omit original content. "No matching items identified" is not proof of
absence. The narrow regression checks are not general relevance certification.

### Evidence-backed inventory foundation (step 6, experimental)

`AnswerResult.items` stores structured candidates:

- Name and conditions.
- Model assessment: `established` or `ambiguous`.
- Uncertainty.
- Document/version identity.
- Supporting evidence.

`established` is a model judgment, not an application-verified fact.

#### Quote validation

1. Ollama selects exact source passages or sentence/paragraph strings through
   the response schema.
2. A validator checks each quote against the cited input passage.
3. Citations are derived from validated support.
4. Invalid quotes/labels get one corrective retry. A second failure publishes
   no completed result.

Supporting records include:

- Original quote and source path.
- Document/version IDs, segment, and location.
- Zero-based, end-exclusive offsets within the extraction segment.

Offsets count Python Unicode characters, not bytes or PDF coordinates. Repeated
quotes retain all matching spans. Input splitting preserves characters and
prefers sentence/paragraph boundaries, but long clauses and page boundaries can
still separate context.

Get full records as JSON:

```bash
.venv/bin/python document_library.py enumerate 'List every amenity in the lease.' \
  --document DOCUMENT_ID --records-json
```

- `--records-json` cannot be combined with `--format`.
- JSON includes private text and paths; protect exported files.
- Compact output is labeled experimental. `Needs review` marks model ambiguity.
- Quote-backed batches are checkpointed privately and revalidated on resume.
- Protocol/schema changes stop reuse of older free-form checkpoints without
  deleting them.

**Quote provenance does not verify relevance, entailment, availability,
completeness, or numerical accuracy.** Records report
`semantic_relevance_verified=false`.

Full-lease testing verified spans and zero-call replay but still found unrelated
items and wrong interpretations. The live relevance regression remains a release
gate, not a passing certification. No totals, professional conclusions, domain
profiles, or automatic semantic deduplication are enabled.

### Human acceptance of inventory candidates

Completed enumerations save candidates locally. New candidates start
`unreviewed`; matching candidates can retain earlier human decisions.

| Output label | Meaning |
| --- | --- |
| `Unreviewed candidate` | No human acceptance |
| `Accepted by reviewer` | Explicit human decision |
| `Needs review` | Model-reported uncertainty; independent of the human decision |

Accepting an ambiguous item does not remove its uncertainty.

1. Inspect saved records without a model call:

   ```bash
   .venv/bin/python document_library.py inventory-review \
     'List every amenity in the lease.' --document DOCUMENT_ID
   ```

2. Use the **same question and selected documents** as the enumeration.
3. Check exact quotes, offsets, `review_id`, and the original document.
4. Record a decision:

   ```bash
   .venv/bin/python document_library.py inventory-review \
     'List every amenity in the lease.' --document DOCUMENT_ID \
     --item REVIEW_ID --decision accepted --note 'Checked the source'

   .venv/bin/python document_library.py inventory-review \
     'List every amenity in the lease.' --document DOCUMENT_ID \
     --item REVIEW_ID --decision rejected --note 'Unrelated to the requested category'
   ```

5. Use `--decision unreviewed` to reset a decision.

Review behavior:

- Full JSON includes private source text and paths.
- Older results may need one new enumeration to populate review records.
- Notes are optional, limited to 2,000 characters, stored locally, and not logged.
- Changes append timestamped `review_history` events; they never erase history.
- This is a local workflow, not authenticated multi-user approval.
- Saved decisions reapply only to matching questions, versions, candidate
  details, and supporting spans. Citation renumbering alone does not invalidate
  a match.
- Changed candidates need new review. Old payloads, questions, and decisions
  remain in private audit tables.
- Stale versions or changed ingestion status require a new enumeration.
- Rejected candidates disappear from compact output but remain in JSON.
- Coverage counts accepted, rejected, and unreviewed records.
- If all are rejected, output says so rather than claiming no matches exist.
- Cached reruns and format-only follow-ups refresh decisions without extraction
  calls. Format-only follow-ups keep their original candidate set.

Human acceptance cannot recover missed items or correct extraction gaps.
`semantic_relevance_verified` stays false, even after acceptance. Inventory review
does not enable calculations; typed facts require separate confirmation.

### Typed facts, corrections and deterministic record queries

Typed facts are human-authored dates, money, quantities, or text.

- Saving or correcting a fact does **not** confirm it.
- Inventory acceptance does not transfer to a fact.
- An optional `candidate_id` links to an archived candidate from the same
  document/version.

#### Create a fact

1. Inspect the current extraction with `show`, or inspect enumeration support.
2. Prepare a payload containing **all** fields below.
3. Replace the example identity and support with real values.
4. Check that the quote supports your interpretation.

```json
{
  "document_id": "DOCUMENT_ID",
  "version_id": 18,
  "name": "Monthly rent",
  "kind": "money",
  "value": "1200.00",
  "unit": "",
  "currency": "USD",
  "period": "monthly",
  "conditions": "",
  "uncertainty": "",
  "candidate_id": "",
  "support": [
    {
      "segment": 1,
      "char_start": 0,
      "char_end": 22,
      "quote": "Rent $1200.00 monthly."
    }
  ]
}
```

This is a schema example, not a fact about your documents.

- Segments are one-based.
- Character offsets are zero-based and end-exclusive.
- At least one exact supporting span is required.
- Quotes and offsets are checked against the current extraction.
- Matching quotes do not prove that a typed value follows from the source.

| Kind | Value | Metadata |
| --- | --- | --- |
| `date` | Valid ISO `YYYY-MM-DD` | Empty unit, currency, and period |
| `money` | Decimal string, never a JSON float | Three-uppercase-letter currency; supported period; empty unit |
| `quantity` | Decimal string | Explicit unit; empty currency and period |
| `text` | Nonempty string | Empty unit, currency, and period |

Value rules:

- Money periods: `once`, `daily`, `weekly`, `monthly`, or `yearly`.
- Numbers allow an optional minus sign, 24 integer digits, and 6 fractional
  digits.
- Thousands separators, exponents, NaN, and Infinity are rejected.
- Currency codes are syntax-checked, not registry-checked.
- No currency, unit, or period conversions are inferred.
- Unresolved uncertainty blocks deterministic queries even after confirmation.

#### Save, confirm, and correct

```bash
# Save a proposed fact from a private JSON file
.venv/bin/python document_library.py fact-save fact.json

# Inspect the returned fact_id and revision
.venv/bin/python document_library.py facts --document DOCUMENT_ID

# Confirm only after checking the value and source
.venv/bin/python document_library.py fact-review FACT_ID \
  --revision 1 --decision confirmed --note 'Checked value and source'

# Correct with a complete replacement payload
.venv/bin/python document_library.py fact-save corrected-fact.json \
  --fact FACT_ID --revision 1

# Inspect immutable revisions and review history
.venv/bin/python document_library.py fact-history FACT_ID
```

- Corrections create a new `unreviewed` revision.
- Previous payloads and decisions remain inspectable.
- Facts cannot move to another document.
- Stale revision numbers are refused.
- Review decisions also include `rejected` and `unreviewed`.
- Source-version or ingestion-status changes make a fact stale.
- To use a stale fact, save a corrected revision against current evidence and
  confirm it.
- Superseded revisions cannot be queried.

#### Run deterministic queries

These commands make **no model calls**:

```bash
.venv/bin/python document_library.py fact-query count --fact FACT_A --fact FACT_B
.venv/bin/python document_library.py fact-query sort --fact DATE_A --fact DATE_B \
  --from-date 2026-01-01 --through-date 2026-12-31
.venv/bin/python document_library.py fact-query compare --fact FACT_A --fact FACT_B
.venv/bin/python document_library.py fact-query sum --fact MONEY_A --fact MONEY_B
```

Every selected fact must be current, confirmed, and free of uncertainty.
Invalid selections fail together; nothing is silently skipped.

| Operation | Rules |
| --- | --- |
| `count` | Counts records, not entities or numeric values; mixed kinds allowed; duplicate IDs rejected |
| `sort` | Compatible values only; ascending; ties by fact ID |
| `compare` | Exactly two compatible facts; reports first value as `less`, `equal`, or `greater` |
| `sum` | Exact decimals; money/quantity only; matching kind, unit, currency, period, and conditions |

- ISO dates sort chronologically, numbers numerically, and text lexicographically.
- Comparison records are sorted for display; `selected_fact_ids` preserves
  comparison order.
- Sums reject overlapping source spans to reduce double-counting. This does not
  detect every semantic duplicate.
- Inclusive date bounds apply only to date count/sort. No matches produces zero
  or an empty list.
- JSON includes selected IDs, contributing records, evidence, locations, quality,
  revisions, review history, units, periods, conditions, and scope.

The selected IDs are the inclusion rule. The application does not decide which
charges belong together, resolve alternatives, or infer eligibility. Results
describe selected confirmed **records**, not complete document totals.

Protect fact payloads, notes, quotes, and exports. They are private data and are
not logged. Natural-language queries can propose selections, but still require
explicit execution.

### Guided document workspace

Use a terminal menu instead of copying document IDs:

```bash
.venv/bin/python document_library.py workspace --model qwen3.5:4b

# Use an isolated acceptance-test catalogue
.venv/bin/python document_library.py \
  --database "$HOME/Documents/archive-it-test/catalogue.sqlite3" \
  workspace --model qwen3.5:4b

# Equivalent if you already defined the archive_test shell function
archive_test workspace --model qwen3.5:4b
```

#### Select documents

1. Choose an initial document by displayed number or exact filename.
2. Use numbers for duplicate filenames; full paths distinguish them.
3. Use **scope** to replace the active set, for example `1,3`.
4. Check each document's extraction, index, warnings, and fact counts.

- Every selected document needs a successful extraction.
- Stale fact counts overlap confirmed/unreviewed/rejected counts.
- A stored index is not a health guarantee. Search still validates compatibility
  and consistency.
- Document selection persists across actions, not across processes.

#### Menu examples

Enter an action name or its displayed number at the **Action** prompt, not the
shell. The examples are illustrative.

| Action | Use it to | Example |
| --- | --- | --- |
| **index** | Prepare the active scope for search | Run before first search and after importing a version |
| **search** | View candidate passages without an answer | `monthly parking` |
| **ask** | Ask a planned question or request a fact proposal | `What is the monthly rent?` |
| **summarize** | Read all selected extracted text | `Summarize the charges and term dates.` |
| **compare** | Compare 2-4 selected documents | `Compare the rent and term dates.` |
| **scope** | Replace selected documents | `1,3` |
| **facts** | Open the model-free workbench | `add`, then `review-pending` |
| **calculate** | Manually preview a fact query | Select `1,2`, choose `sum`, inspect, then `run` |
| **selection** | Replace facts in a pending proposal | `1,3` or `1-3`; comparison order matters |
| **approve** | Review and run a ready proposal | Enter `run`; Enter alone cancels |
| **cancel-query** | Discard a pending proposal | Ask again for a fresh preview later |
| **documents** | Return to document selection | Choose a number or exact filename |
| **inspect** | Read evidence from the last completed result | Choose citation `1`, then `segment` |
| **quit** | Exit | Saved facts and decisions remain |

Action rules:

- Index/search/ask use the active scope. Indexing is never automatic.
- Summaries and comparisons need no search index and allow at most four
  documents. Citations do not establish which agreement controls.
- Fact editing and manual calculation need a single-document scope.
- **selection**, **approve**, and **cancel-query** need a pending **ask**
  proposal. Manual **calculate** has its own preview/run flow.
- Blocked previews cannot be approved.
- Scope changes clear prior query/inspection state and pending approval.
- Missing indexes require **index**. Incompatible or damaged indexes require the
  explicit CLI `index --rebuild`; the workspace does not rebuild automatically.

#### Read search results and inspect evidence

Workspace **search** displays passages in retrieval order:

- Numbered headers identify filename, version, segment, and available locations.
- Passage text is wrapped without omission.
- Extraction issues, failed latest ingestion, and coverage remain visible.
- Numbers match **inspect**.
- The standalone CLI `search` still returns `passages`/`coverage` JSON.

To inspect:

1. Complete a search, answer, summary, or comparison.
2. Choose **inspect**, then a citation number.
3. Read the supplied source passage separately from the model interpretation.
4. Use **segment**, **previous**, or **next** for additional extracted context.
5. Press Enter to leave context, then Enter to return to the workspace.

Inspection details:

- Shows exact text, full paths, version, segment, location, quality, and
  character offsets.
- Use the standalone `search` JSON output for document/passage IDs and hashes.
- Marks supplied-but-uncited passages.
- Labels nearby context as **not evidence used for the answer**.
- Disables nearby navigation if the source version changed.
- Flags later failed ingestion.
- Makes no model calls and does not verify interpretation.
- Keeps results only for the workspace session.
- New actions, scope changes, or cancellation clear inspection results.
  Approval actions do not generate new evidence.

#### Progress, cancellation, and privacy

- Service actions show stage, model, and elapsed time on stderr.
- Heartbeats appear every five seconds while waiting.
- Generation shows batch/request/retry counts; synthesis adds checkpoints.
- Progress contains no source text, questions, answers, or hidden reasoning.
- Ctrl+C during an action returns to the menu. EOF exits the workspace.
- `/cancel` abandons the current prompt.
- Cancellation clears pending approval and incomplete query/inspection state.
- Saved facts, decisions, and validated checkpoints remain.
- Rerun identical synthesis requests to reuse checkpoints.
- Ollama may still finish an already submitted request. Client cancellation
  does not stop the shared server.

Browsing, status, fact review, and manual calculations need no model calls.
Query clients are created only when needed. Override models with `--model`,
`--planner-model`, `--embedding-model`, or `--enumeration-model`.

Expected service/validation failures return to the menu without changing
documents. There is no automatic ingestion, rebuild, model download, or bulk
confirmation.

Terminal output contains private paths, text, and facts. Protect captures as
carefully as exports. Scope selection does not prove that documents belong
together or establish precedence.

#### Example: review facts and calculate monthly charges

Suppose a synthetic document states:

- Rent: USD 1200 monthly.
- Parking: USD 50 monthly.
- Deposit: USD 500 once.

1. Start the workspace and select the already-ingested document.
2. Choose **index**, then **search** for `monthly parking` if you want to inspect
   retrieval.
3. Choose **facts** and **add** each money fact with its exact evidence.
4. Set currency to `USD`; use `monthly`, `monthly`, and `once` respectively.
5. **Save**, then **confirm** each fact after checking it. Alternatively, choose
   **leave** and review later with **review-pending**.
6. Return to the workspace. **Ask**:
   `What is the total of the confirmed monthly charges?`
7. Check that rent and parking are selected and the deposit is omitted.
   Inspect evidence, periods, conditions, and blocking reasons.
8. If needed, use **selection** with the displayed rent/parking numbers. Do not
   assume they are always 1 and 2.
9. Choose **approve**, inspect the preview again, then enter **run**.
10. Expect USD 1250 monthly over those selected records, not a verified complete
    document total.

For a model-free route, use **calculate**, select rent and parking, choose
**sum**, inspect, and **run**. Including the one-time deposit must block the sum
because periods differ; it must not silently omit the deposit.

To cancel, use **cancel-query** or press Enter at the approval menu. New
questions, processing actions, workbench entry, manual calculations, document
changes, and exit discard pending natural-language approvals. Saved facts and
review events are never rolled back by navigation.

### Interactive fact workbench

The workbench is local and model-free. It avoids manual JSON and offset entry.

```bash
.venv/bin/python document_library.py fact-workbench --document DOCUMENT_ID

# Also browse a saved single-document inventory
.venv/bin/python document_library.py fact-workbench --document DOCUMENT_ID \
  --question 'List every amenity in the lease.'
```

It operates on one document at a time.

| Action | Behavior |
| --- | --- |
| **add** | Author a fact with selected source evidence |
| **similar** | Start a new fact using editable kind/unit/currency/period defaults |
| **candidate** | Prefill from a saved candidate; question must match exactly |
| **edit** | Create a corrected, unreviewed revision |
| **review** | Confirm or reject the current revision |
| **review-pending** | Review each unreviewed fact in sequence |
| **calculate** | Select facts, preview compatibility, then choose whether to run |
| **quit** | Exit |

**similar** copies only type/unit/currency/period defaults. It never copies name,
value, evidence, conditions, uncertainty, candidate link, or confirmation. Select
fresh evidence and explicitly save/review the new fact.

**candidate** does not accept the inventory candidate or confirm the new fact.

**review-pending**:

- Shows evidence and asks confirm/reject/leave separately for each record.
- Enter leaves the record unchanged.
- Confirmed/rejected facts are not queued.
- Stale facts need correction with fresh evidence.
- `/cancel` stops the queue but preserves recorded decisions.

#### Add or correct a fact

1. Choose a segment and read its full text.
2. Enter an exact substring, or press Enter for the whole segment, up to
   4,000 characters.
3. If the substring repeats, choose its occurrence using offsets and context.
4. Add more supporting spans if needed. The workbench computes offsets.
5. Enter name, kind, value, and applicable units/currency/period.
6. Enter conditions and uncertainty explicitly.
7. Inspect the draft and source context.
8. Choose **save**. The default is **cancel**, which writes nothing.
9. Separately choose **confirm**, **reject**, or **leave**. The default is
   **leave**.

Input tips:

- Enter keeps a displayed default.
- `/clear` empties a text field.
- Select a whole segment for multiline evidence, or use JSON for finer spans.
- Invalid values can be edited or cancelled; no invalid revision is published.
- Optional private review notes are stored, not logged.

Cancellation and consistency:

- `/cancel` abandons an action.
- EOF/Ctrl+C exits the workbench; unsaved drafts are discarded.
- Saved revisions and decisions remain.
- Saving without confirmation leaves a fact unreviewed.
- Version/revision checks prevent silent overwrite of changed data.
- Stale facts need fresh evidence and a corrected revision.
- There is no bulk confirmation, inferred value, or implicit approval.

For repeated entry, **add** the first fact, use **similar** for the next, then
review drafts with **review-pending**.

Keep terminal captures private. The workbench does not improve automatic
semantic extraction or prove completeness.

### Calculation preview and explicit execution

In the workbench:

1. Choose **calculate**.
2. Select comma-separated fact numbers in the desired order.
3. Choose `count`, `sort`, `compare`, or `sum`.
4. For date count/sort, optionally supply inclusive ISO bounds.
5. Inspect the preview.
6. Choose **run**, or press Enter to **cancel**.

Selection rules:

- `1-3,5` selects 1, 2, 3, 5.
- `3,1-2` selects 3, 1, 2. Order matters for comparison.
- These are catalogue-number ranges, not date/value filters.
- Duplicate, overlapping, descending, or out-of-range selections are rejected.
- At most 128 records may be selected.
- Ineligible records block the preview; ranges do not silently filter them.

The preview shows:

- Selected values, revisions, confirmation, conditions, uncertainty, and quality.
- Exact supporting evidence.
- Passed checks or blocking reasons.
- Selected IDs excluded by date bounds.
- Unselected document facts separately from query inputs.
- Operation, bounds, and selected-record scope.

The preview does **not** compute results. It makes no completeness claim and
infers no conversions or inclusion rules.

- Blocked previews offer no run option.
- `/cancel`, EOF, and Ctrl+C stop execution.
- Calculations do not save facts or change review decisions.

#### Scripted previews

```bash
.venv/bin/python document_library.py fact-query sum \
  --fact FACT_A --fact FACT_B --preview

# Copy preview_token from the result
.venv/bin/python document_library.py fact-query sum \
  --fact FACT_A --fact FACT_B --expected-preview PREVIEW_TOKEN
```

- `--preview` and `--expected-preview` are mutually exclusive.
- The token binds operation, ordered IDs, bounds, revisions, source status, and
  review history.
- Any change, even a new confirmation event, requires a fresh preview.
- Workbench execution always uses this guard.
- Calculation reads one consistent execution-time database snapshot.
- The token is a consistency check, not authentication or an approval credential.
- A blocked CLI preview returns `ready=false` with reasons. That is successful
  inspection, not a successful calculation.
- Unknown IDs, duplicates, and malformed query shapes fail explicitly.
- Plain `fact-query` calls still calculate directly, with confirmation and
  compatibility checks.

### Natural-language reviewed-fact proposals

First author and confirm typed facts, then select documents explicitly:

```bash
.venv/bin/python document_library.py ask \
  'What is the total of the confirmed monthly charges?' --document DOCUMENT_ID
.venv/bin/python document_library.py chat --document DOCUMENT_ID
```

The planner proposes an operation and ordered eligible facts, **not an answer**.

Supported:

- Record count.
- Ascending compatible-value sort, including dates.
- Two-value comparison.
- Compatible money/quantity sums.
- Inclusive ISO bounds for date count/sort only.

Unsupported:

- Conversion or annualization.
- Professional judgment.
- Grouped rankings or entity counts.
- Descending sorting.
- Completeness claims.

Explicit conversion, annualization, ranking, and descending-sort wording is
guarded before planning. Other interpretation still depends on the model.
Ambiguous requests should produce clarification.

#### Check both selections and omissions

The preview includes selected evidence, conditions, revisions, checks, and a
numbered catalogue.

- Omitted records retain evidence and reasons: stale, unconfirmed, uncertain,
  or simply not proposed.
- Invented, duplicate, or ineligible planner IDs fail.
- Incompatible facts block the preview rather than being dropped.
- A model can prefilter date candidates incorrectly. Out-of-range omitted dates
  have deterministic bounds notes, but you must still inspect the whole set.
- Small selections do not prove a complete inventory.

#### Approve in chat

| Command | Effect |
| --- | --- |
| `/facts-select 1,2` | Replace selection in that order and create a new preview |
| `/facts-run TOKEN` | Run the exact current ready preview |
| `/facts-cancel` | Discard without calculating |

- First/second order matters for comparison.
- Choosing an ineligible record blocks execution.
- Ordinary replies such as "yes" never approve.
- A new question, `/select`, `/all`, or `/reset` discards the proposal.
- To change operation or bounds, ask again or use `fact-query --preview`.
- Any catalogue change, including omitted/new facts or review events, invalidates
  the chat proposal.
- Execution also checks the selected-record token.
- Proposals are session-only and single-use. They save no facts or decisions.

#### One-shot requests and planner limits

- One-shot `ask` prints a preview and shell-quoted `fact-query` command.
- The command uses the same database and `--expected-preview` token.
- It is **not executed automatically**.
- Edit selections through chat, the workbench, or a new explicit preview.
- The printed command checks selected records, not later changes to omitted
  facts. Ask again if the catalogue changes.
- `plan` shows routing only; it does not call the fact-selection model.
- Fact planning sends typed names, values, units, conditions, and eligibility to
  the local planner, not source quotes or review notes.
- Limits are 128 facts and a 6,000-byte prompt. Larger scopes fail, not sample.
- Narrow the document scope or use explicit fact IDs.
- Preview/execution do not call the answer model or retrieval service.

Keep output private. Selection errors and incomplete human-authored facts remain
possible; approval does not establish a document-wide total.

### Supported extraction and provenance

| Format | Representation | Location |
| --- | --- | --- |
| UTF-8 TXT, optional BOM | Paragraphs with internal line breaks | Original line start/end |
| Text PDF | Per-page text | One-based page |
| Scanned PDF | Local English OCR for textless pages | Page and OCR method |
| PNG/JPEG/single-frame TIFF | Local English OCR | Image and OCR method |
| DOCX | Body paragraphs/headings and table rows | Block/row and heading |

- DOCX table rows are JSON cell arrays, not flattened prose.
- DOCX locations are not rendered page numbers.
- No automatic classifications, inferred dates, or domain fields become facts.

#### Identity and history

Each successful version retains:

- Exact original bytes and SHA-256 hash.
- Format and extractor/parser version.
- UTC ingestion timestamp.
- Extracted segments, issues, and OCR status.

Version rules:

- Identity uses the resolved path, not just the filename.
- Moving a file creates another document.
- Identical bytes at different paths remain separate sources.
- Timestamps are ingestion times, not effective dates.
- Unchanged versions reuse extraction.
- Changed bytes create a new version; old versions remain inspectable/exportable.
- Extractor-profile changes trigger re-extraction even for unchanged bytes.
- Extraction v3 records relevant PDFium, Pillow, fontTools, and Tesseract versions.
- Returning to previously ingested bytes makes that version current again.
- Snapshot, segments, and current-version pointer commit atomically.
- Failed updates preserve the prior successful version and record the failure.
- `list` separates current quality from latest-attempt status.
- Missing source files do not delete retained records.
- Use one ingestion process at a time.

### Quality and limitations

| Status | Meaning |
| --- | --- |
| `extracted` | Supported extraction completed; accuracy/completeness not verified |
| `partial` | Known gaps or review requirements exist |

Partial issues can include:

- PDF pages without text.
- DOCX images.
- Repeated PDF page text or page-edge lines.
- Font or unknown parser diagnostics.
- OCR requiring review.

Both statuses retain issue flags. PDF object-header whitespace warnings alone
do not downgrade quality. Parser messages are not logged.

**PDF**

- Repeated page text triggers page-bounded PDFium re-extraction, not blind
  deduplication.
- Content outside the visible page is excluded.
- Remaining duplicates and repeated page-edge phrases are retained and flagged.
  Repeated clauses can also trigger the warning.
- Layout, tables, column coordinates, and multi-column reading order are not
  verified.

**DOCX**

- Includes body paragraphs/tables and default, first-page, and enabled even-page
  headers/footers.
- Records section/area/block locations.
- Linked header/footer parts are included once.
- Text boxes, tracked revisions, nested-table fidelity, and embedded objects
  remain unverified.
- Embedded images are flagged, not silently OCRed.

Source references help compare extraction with retained originals. They do not
prove that every meaningful field was captured.

### Local OCR setup and limits

Install Tesseract with English language data. On macOS:

```bash
.venv/bin/python -m pip install -r requirements.txt
brew install tesseract
tesseract --list-langs
.venv/bin/python document_library.py ingest /path/to/scanned.pdf /path/to/receipt.png
```

OCR behavior:

- Runs locally; no external OCR service receives content.
- Textless PDF pages use rendering/OCR automatically.
- Images use OCR directly.
- Native PDF text is preferred.
- Images on otherwise text-bearing PDF pages are not automatically OCRed.
- OCR results are `partial`, with `ocr_used=true`,
  `ocr_text_requires_review`, and `method=ocr_tesseract_eng`.
- Empty extraction, missing engines/language data, timeouts, and resource limits
  fail explicitly with fixed reasons.
- Important amounts, identifiers, tables, handwriting, and signatures still
  require comparison with originals.

Unsupported inputs include password-protected PDFs, legacy `.doc`, multi-frame
images, HEIC, and macro documents.

#### Resource limits

| Resource | Limit |
| --- | --- |
| Non-PDF input | 25 MiB |
| PDF input | 160 MiB |
| PDF pages | 1,000 |
| Expanded DOCX/package or PDF page content | 100 MiB |
| Extracted characters | 2,000,000 |
| Page-bounded worker deadline | 300 seconds per document |
| Tesseract deadline | 60 seconds per page |
| OCR pages | 50 per document |
| Render resolution | At most 200 DPI |
| Render size | 16 million pixels; 6,000 pixels per side |
| Source image size | 40 million pixels |

- Images are downscaled, never upscaled.
- Extraction/rendering uses a separate worker for page-bounded processing.
- Worker timeouts stop its process group, including OCR.
- Private temporary files are removed after completion/failure.
- Temporary storage also needs disk encryption.
- These are application limits, not a full sandbox or hard memory limits for
  every native parser. **Ingest trusted files only.**

Re-ingest to obtain corrected extraction, then run `index`. Historical originals
and extractions remain available.

#### Storage privacy

- The SQLite catalogue contains **unencrypted originals, text, embeddings, and
  historical versions**.
- Protect the database, backups, and temporary storage with permissions and disk
  encryption.
- Original source files are never modified.
- Terminal text and metadata are sensitive.
- Logs use stages, counts, timings, statuses, and safe IDs, not content or names.
- Failed attempts log a fixed reason. Extraction status is logged after
  diagnostics are classified.
- There is no deletion command yet. Retained versions and backups persist.

## Ollama in Docker

On Apple Silicon, prefer native Ollama for Metal acceleration. Native and Docker
services use the same loopback API but separate model stores.

1. Stop native Ollama before binding a container to port 11434.
2. Start Compose and install the required models:

   ```bash
   docker compose up -d
   docker compose exec ollama ollama pull nomic-embed-text
   docker compose exec ollama ollama pull deepseek-r1:8b
   docker compose exec ollama ollama pull qwen3.5:4b
   ```

3. Check `ollama ps`, or `docker compose exec ollama ollama ps`, for the
   PROCESSOR column. `100% CPU` means inference is not GPU-offloaded.
4. To switch back to native Ollama, stop the container first and ensure the
   native store has the required models.

Deployment notes:

- Never run both services on the same port.
- The Compose API binds to host loopback only. It has no application
  authentication; do not expose it publicly.
- Docker volumes persist data but do not encrypt it.
- Do not mount credentials or the Docker socket.
- Docker on macOS may use CPU inference and run more slowly. Adjust request
  timeouts if needed.
- The application does not switch services, download models, or add parallel
  inference automatically.
- GPU acceleration is independent of checkpoints and budgets.
- For repeatable deployments, set `OLLAMA_IMAGE` to a verified tag or digest.
  The development default is `ollama/ollama:latest`.

## Run and rebuild

These commands run the **separate warning chatbot**, not the personal catalogue.

```bash
.venv/bin/python chatbot_tech_doc.py
.venv/bin/python chatbot_tech_doc.py --model qwen3.5:4b
.venv/bin/python chatbot_tech_doc.py --rewrite-model qwen3.5:4b
.venv/bin/python chatbot_tech_doc.py --rebuild-index
.venv/bin/python chatbot_tech_doc.py --stats
.venv/bin/python chatbot_tech_doc.py --stats-json
.venv/bin/python chatbot_tech_doc.py --stats-json --fail-on-stale
```

#### Statistics and index validation

- `--stats` reports source size, document counts, warning counts, and checks.
- `--stats-json` returns the same information as JSON.
- Checks cover the source/schema/model manifest, metric, and document IDs.
- Missing indexes report unavailable checks as `null` in JSON.
- Statistics never start chat, call Ollama, create an index, or alter one.
- `--fail-on-stale` is valid only with a stats option. It returns 1 for a missing
  or mismatched index and 0 for a current one.

Index rules:

- Each warning-table row becomes one complete warning/procedure document.
- Storage is `data/chroma_warnings_v1`; `data/chroma_db_nomic` is untouched.
- The manifest checks source hash, row schema, embedding model, cosine metric,
  and document IDs.
- Mismatches require explicit rebuild.
- `--rebuild-index` replaces only `warning_rows`, not other collections/folders.
- Use one writer for initialization/rebuild. This is not a multi-process
  ingestion transaction.
- Failed builds need another explicit rebuild.
- Answer-model changes need no re-indexing.
- Embedding, parser, source, or metric changes do.
- Configuration constants are at the top of `chatbot_tech_doc.py`.

Normal questions retrieve two passages. Source labels identify candidates, not
verified claims. Empty retrieval skips generation. Check the original manual
for safety-critical instructions; prompts cannot guarantee abstention or prevent
prompt injection.

### Complete warning lists and follow-ups

To list the complete indexed warning catalogue:

- Enter `/warnings`.
- Or ask `list all of the possible warnings`.
- A recognized contextual request, such as
  `There are other faults. list them too.`, also returns the full list.

The list is alphabetically sorted and includes source filenames. It reads
validated warning metadata directly, with no embeddings, similarity search,
rewrite call, or answer generation.

Limits:

- Recognition covers unfiltered warning-list requests. Use `/warnings` if your
  wording is not recognized.
- `list warnings about oil` uses similarity retrieval and is not exhaustive.
- The catalogue covers indexed rows, not every possible vehicle warning.

Follow-up rewriting:

| Setting | Value |
| --- | --- |
| History | At most five complete exchanges, plus a character budget |
| Rewrite model | Qwen, thinking disabled |
| Rewrite output budget | 128 tokens |
| Rewrite shape | One nonempty line, at most 512 characters after cleanup |
| Answer output budget | 2048 tokens by default |

- Truncated, oversized, empty, or multiline rewrites fail before retrieval.
- Ask a standalone question to proceed; there is no unresolved fallback search.
- Use `--rewrite-model` for another model that reliably emits short responses.
- Local validation found DeepSeek exhausted the rewrite budget; Qwen completed
  the tested rewrite in 15 tokens.
- Normal follow-ups need the rewrite model installed. Catalogue lists do not.
- No automatic model download or fallback occurs.
- `exit`, `quit`, Ctrl+C, or Ctrl+D stop chat.
- Expected service/output failures do not enter history; unexpected bugs
  propagate.
- Client interruption does not guarantee server-side cancellation.

## Logging

The CLI reads `logging.json` before initialization. Default output is UTF-8 at
`logs/archive-it.log`. No extra dependency is needed.

```bash
.venv/bin/python chatbot_tech_doc.py --log-config /path/to/logging.json
```

| Field | Default | Meaning |
| --- | --- | --- |
| `format` | `json` | JSON Lines; use `text` for traditional headings and indented payloads |
| `level` | `DEBUG` | Shipped setting; use `INFO` for less detail |
| `file` | `logs/archive-it.log` | Absolute path or relative to the config file |
| `max_bytes` | `5242880` | About 5 MiB per file; minimum 1024 |
| `retained_files` | `5` | Active file plus archives; minimum 2 |

#### Rotation and startup

- Defaults retain the active log plus `.1` through `.4`, about 25 MiB total.
- Rotation occurs before a record exceeds the limit; one oversized record can
  still exceed it.
- Settings apply on restart.
- Configurations without `format` also default to JSON Lines.
- Switching formats rotates the previous active log before writing new events,
  preventing mixed-format active files. Existing archives retain their original format.
- Lower retention does not remove archives from a previous larger setting.
- Use one process per log file. Rotation is not multi-process safe.
- Invalid config or file-opening failures stop startup rather than disable logs.
- Logs are ignored by Git but are not encrypted.

#### What is recorded

| Level | Content |
| --- | --- |
| INFO | Lifecycle, extraction/index counts, reuse/rebuild, retrieval/request completion, outcomes |
| DEBUG | Stage starts, timing, input/context sizes, history counts, index decisions, safe stack locations |
| ERROR | Failures at either configured level |

DEBUG also records output lengths, cleaned rewrite lengths, recognized completion
reasons, and numeric token/duration metadata when supplied by Ollama.

#### Per-query prompt capture

The browser UI has an unchecked-by-default **Log model request and response JSON for this query**
option for ask, summarize, compare, and note preparation. When selected, the application log
records the original Ollama HTTP request JSON and assembled response JSON during that query,
including planning, answer/synthesis batches, and corrective retries. Records use INFO level,
so they are captured with either supported logging level. Search and index do
not send model prompts.

Requests and responses can contain the question, selected document filenames, and excerpts from
private documents. Enable this only when needed; application logs are local but
not encrypted. Capture is limited to the opted-in query. Without the option,
requests and responses are not recorded.

With `format=json`, each line is a complete event object with `timestamp`,
`level`, `logger`, `pid`, `thread`, and `message`. Captured model events also
have `operation`, `event`, `request_id`, and a nested `payload` object;
response events include `capture_format=assembled`, `chunks` (the number of
received JSON chunks), and `stream_complete`. The `payload` is not an escaped JSON string.
Use a JSON viewer to format individual events for display.

The `model_request` event contains the actual request body, including `model`,
`messages` (Ollama roles such as `system` and `user`), `format` (the required
output JSON schema), `options`, `think`, and `stream` when sent by the SDK.
One `model_response` event is recorded per model call, not per token. Its
payload is reconstructed from the stream: `message.content` and
`message.thinking` contain concatenated deltas, tool-call lists are appended,
and other fields retain their latest values, including final completion/token
metadata. `capture_format=assembled` distinguishes this reconstructed object
from original wire JSON. Image data is redacted from captured requests; other
fields represent the HTTP payload. Model streaming
is unchanged. The `request_id` connects the request and assembled response.
Neither event is the application's rendered answer.
With `format=text`, JSON objects are displayed below `json=` with two-space indentation.
JSON strings retain their escaping; copy the complete object below `json=` into
a JSON viewer to inspect it. Interrupted streams emit one partial assembled
response on close with `stream_complete=false`; incomplete JSON fragments are
not included, and completion metadata is not invented. A completed stream has
`stream_complete=true` only when Ollama sends `done=true`. Injected non-Ollama test
models instead produce explicitly labeled `application_prompt` and
`application_response` objects; those are not HTTP payloads.

Never recorded, even with prompt capture enabled:

- Embeddings or exception messages.
- Images or base64 image data in model request captures.
- Source lines or local variables from stack traces.

DEBUG stack records include code paths, functions, and line numbers. Third-party
HTTP/model/database debug logs are not captured because they can expose content.
Application logs do not cover Ollama server internals.

Programmatic callers can use `app_logging.configure_logging(config_path)`.
Importing modules creates no log files or model clients.

## Tests

Default tests use isolated catalogues and synthetic data. Live tests require
installed local models and explicit opt-in flags.

Install the test runner first if needed:

```bash
.venv/bin/python -m pip install pytest
```

### Retrieval and answer acceptance benchmark

The benchmark separates evidence selection from live answer quality. It creates
fictional TXT, DOCX, and text-PDF documents and tests nine scenarios per format.

| Case | Required behavior |
| --- | --- |
| Landlord address, straight possessive | Use the landlord contact, not agent-name-only or tenant fields |
| Landlord address, curly possessive | Same evidence and answer |
| Landlord address, paraphrase | Resolve "address of the landlord" to the contact block |
| Specific utilities | Name the list and preserve optional charging conditions |
| Term dates | Use beginning/end dates, not signatures |
| Conditional payment | Keep optional use, USD 12, and per-use billing |
| Conflicting fees | Keep USD 40 and USD 65 plus precedence uncertainty |
| Missing pool hours | Report insufficient evidence, not office hours or document-wide absence |
| Supplier address | Use the supplier contact, not delivery or address-change text |

#### Run deterministic checks

```bash
.venv/bin/python -m pytest tests/test_document_acceptance.py -q
```

- Runs 27 retrieval/prompt cases, seven negative controls, and three positive
  citation/equivalent-wording controls.
- Uses uninformative synthetic vectors to exercise keyword/heading ranking.
- Checks evidence actually packed into the bounded prompt, not just search hits.
- Checks scope, versions, offsets, provenance, and quality.
- Stubs answer generation; it does not measure model accuracy.

#### Run live checks

```bash
RUN_OLLAMA_TESTS=1 .venv/bin/python -m pytest tests/test_document_acceptance.py -v

# Repeat every live case independently
RUN_OLLAMA_TESTS=1 RAG_ACCEPTANCE_REPEATS=3 \
  .venv/bin/python -m pytest tests/test_document_acceptance.py -v

# Evaluate DeepSeek instead of the historical Qwen baseline
RUN_OLLAMA_TESTS=1 RAG_ACCEPTANCE_MODEL=deepseek-r1:8b \
  .venv/bin/python -m pytest tests/test_document_acceptance.py -v
```

- Live cases use `nomic-embed-text` and Qwen unless overridden.
- `RAG_ACCEPTANCE_REPEATS` is a positive integer; default 1.
- Repetitions get separate `run-N` IDs. Any failure fails the suite.
- Each case checks evidence, expected claims/qualifications, linked citations,
  distractors, and insufficient-evidence behavior.
- Wrong-answer controls detect missing qualifications, incorrect citations,
  invented hours, and unsupported conclusions.
- There is no averaged score, expected-failure marker, or retry beyond the
  application's existing corrective retry.
- Reports include model, case, evidence count, and model-request count.

Passing repetitions are stability checks, not statistical accuracy estimates.
The oracle uses normalized text/regex checks, not entailment proof or another
LLM. Equivalent wording may need oracle review; do not remove required facts to
force a pass.

#### Historical validation results

These are recorded development runs, not promises for new environments.

| Stage | Recorded result | Interpretation |
| --- | --- | --- |
| Earlier baseline | 60 passed: 33 deterministic + 27 live | Later runs exposed failures despite correct evidence |
| Qwen quote-first full run | 51 passed, 9 failed | Address omissions and unrelated tenant-address answers |
| Scope-guard-only, three repetitions | 84 passed, 30 failed | Fidelity failures remained unresolved at that stage |
| Targeted DeepSeek fixes | 9 passed | Three repeats each: TXT conflict, TXT supplier, DOCX curly possessive |
| Compact-prompt checks | 18 passed across two runs | Conflict/utilities across three formats; interrupted after 14, then four completed |
| Source-ID/stable prompts, full DeepSeek | 64 passed | One live repetition |
| Source-ID/stable prompts, repeated DeepSeek | 118 passed | 81 live + 37 deterministic/control checks; about 59 minutes |
| Regression suite at that revision | 698 passed, 46 skipped | Historical count, not the current suite size |

Additional notes:

- Targeted fixes did not initially hold on full runs.
- The conflict oracle accepts "does not clarify if/whether"; merely listing two
  fees still fails a negative control.
- Multiline findings have deterministic claim-linked-citation coverage.
- DOCX conflict omission was reproduced before the compact-prompt change.
- PDF truncation was intermittent.
- Required claims, qualifiers, forbidden conclusions, and citation checks were
  retained. The compact/source-ID revisions did not relax token limits.
- Live output can vary with model, version, machine, and run.

Benchmark boundaries:

- Fictional temporary data only; no personal catalogue changes.
- No model downloads or production prompt/ranking modifications.
- An unselected distractor checks scope isolation.
- Tests focused retrieval/answers directly, not planner routing, OCR, complex
  tables, enumeration, or whole-document synthesis.
- Enumeration accuracy failures remain separate and unresolved by this suite.

### Workspace workflow acceptance

This suite exercises actual menus, planner protocols, query sessions,
retrieval/synthesis, and source inspection with synthetic TXT/DOCX/PDF catalogues.
Default tests replace model/embedding responses, not query/synthesis services.

Checks include:

- Search, focused-answer, and direct-summary routing.
- Exact source spans, scope isolation, and model-free inspection.
- Amounts, dates, conditions, conflicts, and linked citations.
- Negative controls that remove or miscite facts.
- Rejection of planner scope expansion and source changes.
- Stale inspection without substituting newer text.
- Cancelled hierarchical synthesis and checkpoint reuse without partial results
  or pending approval.

Protocol safeguards covered:

- Topic-based summaries read the document without requiring an index.
- Explicit clause/passage explanations remain distinct.
- Per-request planner schemas constrain IDs to the current scope.
- Application validation still rejects unknown/out-of-scope IDs.
- Synthesis keeps conditions/frequencies attached to obligations and cites all
  supporting passages.
- Direct single-document summaries omit redundant document aliases. Multiple
  documents remain distinct.
- Returned evidence retains full provenance.

**Date-presence guard**

- Each finding's ISO dates and full English month-name dates must occur in its
  cited originals.
- Equivalent forms such as `2027-01-01` and `January 1, 2027` are accepted.
- Dates supported only by unrelated passages fail before publication/caching.
- Input notes, reductions, final answers, and checkpoints receive this check.
- Old checkpoints without its validation key are not reused.
- Failures share the single corrective retry.
- This checks presence, not event identity or entailment. It does not verify
  amounts, utility responsibilities, or other date formats.

Live failures report captured workspace output/errors. Qualification checks
accept "once" and "one-time"; negative controls still reject monthly deposits.

Run deterministic checks:

```bash
.venv/bin/python -m pytest tests/test_document_workspace_acceptance.py -q
```

Run the separate live summary/inspection smoke suite:

```bash
RUN_WORKSPACE_SMOKE_TESTS=1 .venv/bin/python -m pytest \
  tests/test_document_workspace_acceptance.py -k live_workspace -q --durations=3
```

- Needs running Ollama, Qwen, and DeepSeek.
- Needs no index or embedding model because summaries bypass retrieval.
- Run serially on memory-constrained machines.
- `RUN_WORKSPACE_SMOKE_TESTS` is independent of `RUN_OLLAMA_TESTS`.
- Checks routing, facts/qualifiers, citations, direct strategy, request bounds,
  and inspection.
- Does not certify general accuracy or test live retrieval, OCR, or complex
  tables.
- Uses fictional temporary fixtures; downloads no models.

### Other regression and integration tests

```bash
.venv/bin/python -m pytest tests/test_vector_store.py -q --basetemp=.pytest_cache/test-data
.venv/bin/python -m pytest tests/test_logging.py -q --basetemp=.pytest_cache/log-test-data
.venv/bin/python -m pytest tests/test_document_library.py -q --basetemp=.pytest_cache/document-test-data
.venv/bin/python -m pytest tests/test_document_search.py -q --basetemp=.pytest_cache/search-test-data
.venv/bin/python -m pytest tests/test_document_query.py -q --basetemp=.pytest_cache/query-test-data
RUN_OLLAMA_TESTS=1 .venv/bin/python -m pytest tests/test_document_query.py -k live_local -q --basetemp=.pytest_cache/live-query-data
RUN_OLLAMA_TESTS=1 .venv/bin/python -m pytest tests/test_document_search.py -k live_local -q --basetemp=.pytest_cache/live-document-data
RUN_OLLAMA_TESTS=1 .venv/bin/python -m pytest tests/test_vector_store.py -k live_local -q --basetemp=.pytest_cache/live-test-data
```

- Default tests isolate databases and use synthetic embeddings.
- Optional tests cover oil-pressure/airbag retrieval and short Qwen follow-up
  rewriting without answer generation.
- Test more paraphrases, ambiguity, and unrelated questions before choosing a
  relevance threshold.
- Use `python -m pip check` for dependency consistency.
- Use `pip-audit` for known advisories. It sends package/version metadata to
  advisory services, not source documents.
- Review compatible upgrades together. Exact pins alone do not establish safety.

## Validated dependency upgrade and temporary Chroma exception

This section records the **October 14, 2026** upgrade and audit. It is not a
current advisory scan or security certification.

Upgrade details:

- `langchain-core==1.6.10`
- `langchain-ollama==1.1.0`
- `langchain-chroma==1.1.0`
- ChatOllama uses `reasoning=True`, replacing removed `extract_reasoning`.
- Models, loopback endpoints, labels, and history behavior were unchanged.

### Validate an isolated environment

```bash
.venv/bin/python -m venv .venv-upgrade
.venv-upgrade/bin/python -m pip install --upgrade 'pip>=26.2'
.venv-upgrade/bin/python -m pip install -r requirements.txt pytest pip-audit
RUN_OLLAMA_TESTS=1 .venv-upgrade/bin/python -m pytest tests/test_vector_store.py -q --basetemp=.pytest_cache/upgrade-test-data
.venv-upgrade/bin/python -m pip check
.venv-upgrade/bin/python -m pip_audit --progress-spinner off
.venv-upgrade/bin/python chatbot_tech_doc.py
```

- Reuse an existing `.venv-upgrade`; do not recreate it just to rerun checks.
- Isolated validation leaves `.venv`, database directories, and the running
  Ollama container untouched.
- Tests use separate databases, not an existing-index migration.
- Back up persistent data before opening it with new dependencies. Existing
  on-disk compatibility was not tested by this upgrade.

### Recorded results

| Check | Result |
| --- | --- |
| Runtime | Python 3.13.12 |
| Tests | 64 passed, including two optional live retrieval cases |
| Models | Existing `nomic-embed-text`; no downloads |
| `pip check` | No broken requirements |
| Auditor | `pip-audit` 2.10.1 |
| Isolated pip upgrade | 25.3 to 26.2.1 |
| Audit findings | ChromaDB only: five entries, four unique advisories |
| LangChain advisories | None reported in that environment |

The old `.venv` was not patched or re-audited. It may retain earlier unused-package
or installer vulnerabilities.

### Temporary Chroma exception

**User-approved exception:** retain `chromadb==1.5.9` for embedded-only local
storage. At that audit, no fixed version was recorded for these advisories:

| Advisory | Reported issue |
| --- | --- |
| [GHSA-f4j7-r4q5-qw2c](https://github.com/advisories/GHSA-f4j7-r4q5-qw2c) | Server collection-creation code execution via `trust_remote_code` |
| [GHSA-36p7-vc44-83pf](https://github.com/advisories/GHSA-36p7-vc44-83pf) | Server collection-update code execution via `trust_remote_code` |
| [GHSA-xph7-9rjv-w5fr](https://github.com/advisories/GHSA-xph7-9rjv-w5fr) | RBAC scope bypass across tenants/databases/collections |
| [GHSA-2wm9-hf6c-p5cr](https://github.com/advisories/GHSA-2wm9-hf6c-p5cr) | Missing server tenant authorization validation |

Deployment constraints:

- Use embedded `PersistentClient`, not a Chroma HTTP server or client.
- Do not use Chroma server APIs, RBAC providers, remote model repositories, or
  `trust_remote_code`.
- Obtain embeddings from local Ollama.
- Keep databases local and trusted.
- Recheck advisories when dependencies change.
- Revisit the exception **before any server, multi-tenant, or remote-code
  deployment**.

These constraints reduce exposure; they do not prove exploitation is impossible.
Do not treat the prototype as dependency-security certified.
