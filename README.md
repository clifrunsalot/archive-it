# Archive It

Archive It is a local-first command-line tool for organizing documents, finding
relevant passages, and asking questions with inspectable source references. It
keeps versioned originals and extracted text in a local catalogue and uses
[Ollama](https://ollama.com/) for embeddings and model-assisted queries.

The repository also includes a separate chatbot for the bundled vehicle-warning
documentation.

**Status:** Experimental personal-use prototype. Extraction, citations, and model
answers are not guarantees of accuracy or completeness. Check important results
against the original documents.

## What you can do

- Import PDF, DOCX, UTF-8 text, PNG, JPEG, and single-frame TIFF documents.
- Retain original files, extraction history, and page, block, or line references.
- Search with keyword and semantic retrieval, then inspect the evidence.
- Ask focused questions, summarize documents, and compare selected documents.
- Author and review evidence-backed facts, then count, sort, compare, or sum
  explicitly selected confirmed records without model calculations.
- Use a guided terminal workspace for document selection and review.

OCR uses local Tesseract with English language data. Automatic inventory
enumeration is experimental; it produces candidates for human review, not a
verified or exhaustive inventory.

## Quick start

### 1. Set up Python

Use Python 3.13, the runtime documented in the project's validation history.
From the repository root, create a virtual environment and install the pinned
dependencies:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The examples use a macOS/Linux shell. If `.venv` already exists, use its
interpreter rather than recreating it.

For scanned PDFs and images, install Tesseract with English language data. On
macOS:

```bash
brew install tesseract
tesseract --list-langs
```

See [OCR setup and limits](./TECHNICAL_GUIDE.md#local-ocr-setup-and-limits)
for supported inputs and extraction constraints.

### 2. Prepare local models

Install and start Ollama, then download the models used by default:

```bash
ollama pull nomic-embed-text
ollama pull deepseek-r1:8b
ollama pull qwen3.5:4b
```

The application connects to `http://127.0.0.1:11434`. Native Ollama is preferred
on Apple Silicon for GPU acceleration; a
[Docker Compose option](./TECHNICAL_GUIDE.md#ollama-in-docker) is also available.
Model downloads require network access, but document queries use the local
service. The application does not download models automatically.

#### Optional medical document model

MedGemma 1.5 4B Q4 is available for **experimental lab-report extraction and
source-grounded explanation**, not diagnosis or treatment. Review the
[HAI-DEF terms](https://developers.google.com/health-ai-developer-foundations/terms)
before installing:

```bash
.venv/bin/python document_library.py install-medical-model --accept-terms
```

This downloads approximately 3.3 GB from the community Ollama package
`dcarrascosa/medgemma-1.5-4b-it:Q4_K_M`, not a Google-published Ollama build.
The tool checks a pinned artifact digest before using it. Installation is
explicit; selecting a missing model produces installation instructions rather
than silently downloading or using another model.

Select that model in the browser's **Answer model** dropdown for lab reports,
or pass it explicitly:

```bash
.venv/bin/python document_library.py summarize 'Describe the reported lab results, preserving values, units, ranges and flags' \
  --document DOCUMENT_ID --model dcarrascosa/medgemma-1.5-4b-it:Q4_K_M
```

Model selection is manual; the tool does not infer a medical document from its
filename. Medical prompts preserve reported values, units, ranges, flags and
dates, keep existing citation validation, and display a clinician-review notice.
These instructions are not clinical validation. This integration uses extracted
text/OCR, **not MedGemma's image input**; verify PDF table alignment and extraction
against the original. It does not replace the planner or embedding model with
MedGemma, but medical ask/chat requests reject non-loopback and cloud-backed
Ollama clients and do not silently fall back to another answer model.

Archive It uses your existing Ollama service without changing its configuration,
cloud settings, installed models, firewall, or other software. The review-added
general model restrictions are not enabled. Defaults use local models, but
selecting a cloud-backed model or alias can send archive content outside the
laptop through Ollama. Model selection and Ollama settings remain under your
control; the existing medical-workflow checks are unchanged.

### 3. Import and explore a document

```bash
.venv/bin/python document_library.py web
```

On first startup, create and confirm a local password in private macOS dialogs
(an interactive, non-echoing terminal prompt on other platforms). Sign in on the
app's login page as **archive**, the initial Administrator. Startup fails closed
if secure setup is unavailable. Existing single-password setups migrate without
changing that password. Use **Show password** on the login page to reveal or hide
what you are typing.

Administrators use **People & roles** to create users and custom roles. Initial
roles are **Administrator**, **Library manager** (add/prepare documents and model
settings), **Researcher** (ask/search/verify), and **Reader** (browse documents).
Everyone shares the same archive; roles control actions rather than document
visibility. Each user's conversation and request controls remain separate.
Use **Change password** and **Sign out** in the sidebar. Browser sessions expire
after 30 idle minutes or eight hours; passwords are not retained in browser
storage, URLs, or logs.

Accounts, roles, and salted password verifiers are stored locally in the
owner-protected `<database filename>.web-auth.json` beside the catalogue.
Administrators can reset user passwords in the UI. If all Administrator
passwords are lost, stop the server and remove only that file, then restart;
this resets all accounts and roles. Login and permissions affect Archive It
only, not Ollama, OS accounts, or other applications. Processing still consumes
CPU, memory, and GPU resources and may compete with other work.

Start at **Overview** and follow **Add → Prepare → Ask & verify**.
These are shortcuts, not compulsory steps. Choose **Add documents**, then
**Choose files** or **Choose a folder** on macOS. Choosing a folder saves it and
discovers its immediate files automatically; subfolders are not scanned.
Original files stay in place. Removing a saved folder does not delete files or
catalogue documents. Manual absolute paths and folder management remain under
**Advanced**. Browser addition/discovery only registers files; it does not parse
them. Authorized users can import standalone absolute paths without saving a
parent folder. Choose **Prepare entire library** before
asking questions. Processing performs extraction/OCR, indexing, cached page-image
rendering, and optional note preparation. Large collections may take hours.

The sidebar separates **Library** (Documents and secondary Preparation & activity)
from **Ask** (Ask documents and Summarize & compare), with **Settings** below.
Use the double-chevron button beside the app name to collapse the sidebar to an
icon rail, and again to expand it; it starts expanded and remembers your choice
while the browser tab stays open. In the rail, point to an icon to see its page
name. Narrow windows keep the **Menu** button instead.
Buttons with a standard meaning, such as save, delete, edit, search, refresh,
close, select all, and the viewer controls, show only an icon. Point to one, or
move to it with Tab, to see its name; disabled buttons still show theirs.
Navigation, the Ask mode buttons, the main submit button (such as **Ask** or
**Find passages**), and document-specific actions keep a text label beside their
icon. The mode buttons only choose what kind of request to make; select the
labelled submit button, or press Enter in the question box, to send it.
Shift+Enter adds a new line. If the request can't be sent yet, pressing Enter
shows the reason in the status line.
Search or filter documents under **Library → Documents**; use the **Select all** or
**Deselect all** icon buttons to change the selection in bulk. Documents appear in a table with **Select**,
**File**, **Status**, **Format**, **Date Processed**, **Issues**, and **Retry**
columns. It is sorted alphabetically by File; choose any column heading to sort by
it, and choose it again to reverse the order. Status and Format are shown as icons
explained by the legend below the table; hover over an icon to see its meaning.
**Issues** lists preparation errors and limitations that need review, plus the
current step or text/visual capabilities. **Retry** (↻) appears only for documents
that are waiting, have an update, or couldn't prepare; it selects just that
document and starts preparing it. Queued and failed documents can be selected
for processing, but queries require prepared versions. The selection is shared
across workspaces.
Use **Choose documents** on an Ask page to review and apply question scope.
**Select All** selects every selectable document; **Deselect All** clears the
chooser. Changes take effect only after **Use these documents**.
The latest result stays with its workspace, while progress and cancellation
remain available across sections. During work, the activity panel shows elapsed
time and the current step; technical history is expandable.
It does not estimate overall completion.
The server listens only on `127.0.0.1`; stop it with Ctrl+C.
For focused questions, **Use prepared notes** is offered only when all selected
documents have current notes for the saved preparation model, and is selected
by default when available. It uses saved preparation and answer models
independently. Notes are candidate evidence, not verified facts, and can miss
relevant material. Broad questions about costs, fees, charges, expenses, or
obligations automatically review the selected documents' extracted text;
**Review matching items across documents** starts that review explicitly.
Requests for separately numbered pre- and post-operation activities use a
structured activity review, even if the planner labels the request as a summary.
Each activity keeps its own timing and source citations; comparable stated
timings determine order, while unclear timings are marked and retain source
order. Timing headings are associated with the quote they precede, so a later
heading does not retime earlier activities in the same passage. Equivalent
activity/timing duplicates are merged; table-of-contents
entries and routine recovery monitoring/equipment are excluded. A phase with
no validated activities is reported as a model result, not as evidence that the
source has none. Incomplete passage validation is disclosed. Activity batches
with no findings are reviewed again on a new request rather than reused from
checkpoints. The model selects source quotes per activity; for a single clear
timed action it omits or leaves untimed, the app can recover the activity from
the exact quote.
The app checks provenance and applies narrow exclusions, but does not generally
verify semantic support or ensure completeness.
Other ordered or step-by-step requests (for example "in chronological
order", "include sequence", "timeline" or "steps") are summarized instead,
because item review keeps only separately listed matches. Cost, fee, charge,
expense and obligation requests stay item reviews. When an item review finds nothing, the
result names the file and offers **Summarize instead** with the same question and
documents. Every generated result shows the model used and whether thinking was
on: the Answer task's Thinking setting applies only to focused questions; item
reviews and structured activity reviews run with thinking off; summaries and
comparisons run with thinking off except on DeepSeek-R1.
When a focused answer has no supporting evidence, the result reports how many
excerpts were reviewed and offers a whole-document review when the selection is
within the configured limit.
For selected numbered multiple-choice quiz exports, ask: **Generate a list per
quiz. Include question count, count of math-related questions, and names of
generic prescription drugs referenced.** The app reviews the saved quiz text
instead of retrieved excerpts. If it cannot reconcile the question structure,
it reports the fields as unavailable. The configured model reviews stems with
calculation cues, and drug names are matched against a bundled US FDA reference
with no external lookup. Verify results against the original quiz.
Full reviews use archive-configured time, call, batch, and document limits;
repeat the same request to resume validated work. Even a complete text scan is
not a guarantee that the model found every relevant item. Summaries,
comparisons, calculations, advice, and the medical model do not use prepared
notes. Reprepare after a document, preparation model, or embedding model
changes. Changing only the answer model does not require preparing notes again.
**Prepare entire library** discovers saved-folder files and prepares the whole
catalogue; **Prepare selected documents** retries just the selection, including
individually imported files. Valid extraction, indexes, page images, notes, and
note checkpoints are reused. The note-preparation budget applies per document,
not to the whole repository. Failures are reported per document without stopping
the rest. Cancellation or restart preserves saved work; rerun Processing to resume.

Readiness is persisted and shown as **Waiting to prepare**, **Getting ready**, **Ready**,
**Ready with limitations**, **Update found**, or **Couldn't prepare**. A note failure does
not discard usable source text and indexes. An image without OCR text can be
ready for visual review but not text questions. Newly discovered changes block
queries until processed; older versions are preserved, not silently substituted.
Files are not monitored between scans. Queries never run extraction, OCR,
indexing, or general note preparation. A blocker offers **Open preparation** or
an explicit **Use only ready selected documents** action; nothing is silently
excluded. **Rebuild the search index** is available for repair and invalidates
repository readiness until affected documents are reprocessed.

**Archive readiness** appears on Overview and Documents, including when you return
the next day. It shows counts for ready documents, limitations, active processing,
documents needing processing, and failures, plus text/visual readiness totals.
Status icons are ✓ ready, ⚠ limitations, ↻ processing, ✎ update found,
⏳ awaiting processing, and ✕ failed. **Documents** shows these icons alone with
a legend; **Processing** shows them in labeled badges. Format icons are colour-coded
file labels: PDF, DOC (Word), TXT (plain text), IMG (image), and ? (unsupported).
Color is supplementary, not the only status indicator.
Successful processing saves a **Last processed** timestamp, displayed in local
time after restarts. Older processed documents show **Not recorded** in the
Documents table and **Completion time not recorded** in Processing rather than an
invented date; they remain usable. Timestamps describe
the last successful processing, not a guarantee that source files have not changed.

Answers list their sources once per cited document, not once per page. For a PDF
or image, **Sources to check** shows how many passages were cited, a compact
"Citations by page" index (for example `p. 1 [1] [2] · p. 3 [3]`), and a single
**Open document viewer** button. The viewer opens at the first cited page; its
toolbar uses standard icons for previous/next page, go to page, zoom out/in,
reset zoom, smaller/larger panel, and pan left/right/up/down. Point to (or tab
to) an icon to see its name. Below the page it
lists the passages cited on that page and which pages have citations. Word and
text files have no page images, so their cited excerpts appear in one expandable
list per document. **Search** results remain individual excerpts because the
excerpts are the result.
Opening a source does not change your question scope. Preparation budgets,
repair operations, optional notes, and raw reports are secondary controls.

**Settings → Processing & AI profiles** stores editable, versioned configuration
in the local catalogue. New archives use `qwen3.5:4b`, thinking off, for preparation,
planning, factual answers and vision, and `nomic-embed-text` for search. Existing
saved model choices and index chunk sizes are migrated without being overwritten.
Choose **Save processing settings** to apply changes; **Use recommended defaults**
only changes the draft until saved. Quick model defaults remain available.
Missing required models produce
explicit setup errors with no automatic substitution. Optional note failures
still permit readiness with limitations; visual-only preparation needs no chat
or embedding model. Settings also offers **Check installed models** and
**Qualify installed vision models**. Medical answers remain explicit opt-in.
Availability is not task certification and models are never downloaded automatically.

Task controls include model tags, thinking, context/output budgets, deadlines and
sampling; new archives default preparation sampling to temperature 0 for
repeatability. The preparation section also configures full-review call, time,
batch, and selected-document limits. OCR controls include languages, layout, DPI,
pixel/page limits, worker deadlines and subprocess threads. Profiles for financial tables, tax records,
legal documents, manuals, receipts and general documents have editable instructions
and filename keywords; custom profiles can be added through the advanced JSON editor.
Installed-model suggestions are filtered by completion, vision or embedding capability.
Filename suggestions are not verified document classification: use **Preparation →
Document preparation profile** to override one explicitly.

Recommended starting limits are 4,096 context tokens, 1,024 output tokens,
300-DPI OCR and one inference request at a time. Embedding inputs are bounded
conservatively by UTF-8 byte size against the configured context. These are
starting settings for an M5/16-GiB laptop, not a runtime memory guarantee.
Presence penalty is not exposed by the installed LangChain integration.
Focused answers can omit or shorten passages to fit the context; source offsets
are retained and the UI reports this limitation. Disabling recovery permits one
generation request per answer or preparation batch.

Answer-only settings do not invalidate preparation. Extraction settings are part
of PDF/image version identities; scheduling changes do not overwrite extraction.
Dependent preparation changes mark readiness stale while preserving originals,
indexes, notes and facts. Chunk/embedding changes require **Rebuild the search index**.
OCR pages checkpoint locally; repeat an interrupted job to resume completed pages.
Configured TIFF preparation supports multiple frames.

**Review prepared data** shows source-linked financial rows, labelled amounts,
legal cost passages and decimal reconciliation. Layout parsing is conservative:
unreadable amounts, unrecognized table lines, conflicting totals and balance
differences require review. Reconciled candidates are **not human-confirmed facts**
and do not establish complete document coverage. PDF layout extraction and OCR
spacing are used; Docling is not installed or enabled.

In the same preparation panel, adopt a candidate or highlight exact source text
to create a typed fact. Check the original, value, currency, period and conditions
before confirming. Load saved facts, explicitly select records, preview the
compatibility checks, then calculate. The existing deterministic fact engine
rejects stale/unconfirmed records, unresolved uncertainty, incompatible units,
overlapping source spans and stale preview tokens. These are totals of selected
records, never certified whole-document totals.
Use **Cancel request** to stop a running browser request at a safe point.
Some synchronous steps must finish first. If the connection is interrupted,
the same browser tab can reconnect to the running request and cancel it, even
after a reload. If the disconnected request finishes, its response cannot be
retrieved; rerun the identical request to reuse any validated checkpoints.
**Reset fields** restores the form
defaults without cancelling work or clearing the conversation.
For explicit summaries and comparisons, set the synthesis time budget (30 to
7,200 seconds) under **Advanced options**; the page shows processing progress. Rerunning the same request
can reuse validated checkpoints and gets a fresh budget. Select **Start from
scratch** to bypass checkpoint reads and writes for a timing run; existing
checkpoints remain intact.

To preview a stored original without a model, select one PDF or supported
image and open **Visual review**. Page 1 appears automatically; use the preview
controls to browse other pages. Select the image to open a resizable panel that
fits the whole page and offers pagination, zoom, and pan. This does not change
the pages selected for review.

For image-based answers, prepare the document, choose an installed vision-capable
model in the vision task settings, then **Qualify installed vision models**.
The UI checks 17 synthetic fields/abstention cases spanning invoices, receipts,
bank statements, tax records, leases, wills, manuals and a blank image. The default
threshold requires all cases to pass. Qualification is bound to the model digest
and vision settings; changing either requires qualification again. This is not
financial/legal accuracy certification.

The legacy CLI benchmark remains separate and uses its original defaults:

```bash
.venv/bin/python document_library.py qualify-vision
```

Qualification tries installed models in that order and selects the first that
answers at least 7 of 10 synthetic invoice amount questions exactly. If none
passes, visual review is unavailable. Re-run qualification if the selected
model changes. This narrow benchmark does not establish accuracy on your
documents or on requests to list all charges.

Choose **Ask documents → Ask about page images** in the browser. Select one PDF or supported image;
the editable page field defaults to the full page range, such as `1-53`. You
can enter smaller ranges or individual pages, such as `1-5, 8`. Reviewing many
pages may take a long time. The model reviews the stored original page images,
not OCR text. The answer lists the reviewed pages with one **Open document
viewer** button instead of a picture of every page. The viewer opens at the
first reviewed page and shows the model's reading and uncertainty for the page
on screen. Compare its unverified interpretation with the page;
values may still be wrong. Visual review does not index documents or modify
their extracted text.

For direct commands, replace `DOCUMENT_ID` with an ID returned by `ingest` or
`list`:

```bash
.venv/bin/python document_library.py index --document DOCUMENT_ID
.venv/bin/python document_library.py search 'payment terms' --document DOCUMENT_ID
.venv/bin/python document_library.py ask 'What are the payment terms?' --document DOCUMENT_ID
```

Without `--document`, direct search and indexing commands use all successfully
extracted documents. Run `index` again after importing changes.

### Bundled warning chatbot

To query the bundled warning documentation instead of your personal catalogue:

```bash
.venv/bin/python chatbot_tech_doc.py
```

This uses a separate persistent index. See the
[warning chatbot guide](./TECHNICAL_GUIDE.md#run-and-rebuild) for index validation,
rebuild commands, and follow-up questions.

## Privacy and limitations

- Defaults process documents, questions, and extracted evidence with local models. The
  application disables LangSmith tracing and optional Chroma telemetry.
- The catalogue stores **unencrypted original documents, extracted text,
  embeddings, and historical versions**. Protect local storage, backups, and
  terminal output with appropriate permissions and disk encryption. There is
  no document-deletion command yet.
- Ingest only trusted files. Parser limits are not a complete sandbox.
- The browser server requires login and enforces roles within Archive It.
  It does not configure Ollama, firewall rules, OS/browser synchronization, or
  unrelated software. Cloud-backed Ollama models can relay inputs externally;
  Archive It does not enforce general local-only model selection.
- The [Git ignore rules](./.gitignore) exclude common private-data locations and
  formats, but do not protect already tracked files or arbitrary personal notes.
  Review staged content before publishing.
- Citations identify source passages; they do not establish that a model's
  interpretation is correct. This tool does not provide professional advice.
- The pinned Chroma dependency has a documented
  [temporary security exception](./TECHNICAL_GUIDE.md#validated-dependency-upgrade-and-temporary-chroma-exception).
  Keep it embedded and local; do not treat this prototype as security-certified.

## Development

Install the test runner and run the regression suite:

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest -q
```

Default tests use synthetic documents and isolated databases. Some extraction
tests need Tesseract; live-model and other opt-in tests have separate setup
requirements described in the [testing guide](./TECHNICAL_GUIDE.md#tests).

## Documentation

The [technical guide](./TECHNICAL_GUIDE.md) contains the full command reference,
architecture and retrieval details, fact-review workflows, extraction limits,
logging configuration, acceptance benchmarks, and dependency validation history.
