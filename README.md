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

For stronger isolation, disable Ollama's cloud features with `OLLAMA_NO_CLOUD=1`
in the **Ollama server's environment**, then restart Ollama, or use its documented
`disable_ollama_cloud` server setting. Setting this only for the Python client
does not reconfigure an already-running server. After downloading, enforce
outbound-network restrictions and test offline if zero-egress assurance is
required. The installer does not change global Ollama settings or firewall rules.
See [Ollama's FAQ](https://docs.ollama.com/faq).

### 3. Import and explore a document

```bash
.venv/bin/python document_library.py web
```

In the browser on macOS, choose **Library → Import**, then **Browse folders**,
select a folder, choose **Save folder**, and then **Refresh folders** to import its immediate
files. Subfolders are not scanned. Removing a saved folder does not delete files
or catalogue documents. To import an individual file, enter its absolute path
and choose **Import file**; import it again to refresh it, or save its parent
folder for bulk refresh. Importing and extracting documents does not require
Ollama; indexing and model-assisted queries do.

The sidebar separates **Library** (documents, import, and processing) from
**Ask** (questions and search, summaries and comparisons, and visual review).
Choose documents under **Library → Documents**; the selection is shared across
workspaces. Use **Library → Processing** to index or prepare documents.
The latest result, request progress, and cancellation remain available when you
switch sections.
The server listens only on `127.0.0.1`; stop it with Ctrl+C.
For experimental note-assisted focused questions, first **Index selected
documents**, then choose **Prepare notes** with the intended answer model.
Preparation can take substantial time and supports up to four documents.
Choose **Ask → Ask & search**, select **Ask a question**, and check **Use
prepared notes** under **Advanced options**. Notes help select
original passages; they are not verified facts, can miss relevant material, and
do not make an answer exhaustive. Summaries, comparisons, exhaustive lists,
calculations, advice, and the medical model do not use this option. Reprepare
after a document, model, or embedding model changes. Existing summaries are
unchanged. A small synthetic Qwen test is not evidence of speed or accuracy on
your documents; DeepSeek preparation timed out in a preliminary test.
To process the whole document list, choose an answer model and click **Index
and prepare all documents**. The app first refreshes saved folders, then
processes the updated catalogue. Use **Index and prepare selected documents**
to retry a selection; it refreshes selected sources in saved folders first.
Set the preparation budget per document if needed.
Current indexes and notes for that model are reused; missing or changed stages
are processed. Documents without an extracted version are reported as
unavailable, and a failure on one document does not stop the others. Review the
per-document results and rerun to retry failures. Cancellation stops at a safe
point; already completed work remains available.
The status list shows saved versions and whether an index or notes for the
selected model exist; processing validates their compatibility. A failed
refresh or missing source is reported, and the previous version is not
processed in that batch. Files are not monitored between refreshes.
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

For image-based answers, install at least one local model (`ollama pull gemma3:4b`,
`ollama pull qwen3.5:4b`, or `ollama pull qwen3-vl:8b-instruct`), then run:

```bash
.venv/bin/python document_library.py qualify-vision
```

Qualification tries installed models in that order and selects the first that
answers at least 7 of 10 synthetic invoice amount questions exactly. If none
passes, visual review is unavailable. Re-run qualification if the selected
model changes. This narrow benchmark does not establish accuracy on your
documents or on requests to list all charges.

Choose **Visual review** in the browser. Select one PDF or single-frame image;
the editable page field defaults to the full page range, such as `1-53`. You
can enter smaller ranges or individual pages, such as `1-5, 8`. Reviewing many
pages may take a long time. The model reviews the stored original page images,
not OCR text. Compare its unverified interpretation with the displayed pages;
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

- Documents, questions, and extracted evidence are processed locally. The
  application disables LangSmith tracing and optional Chroma telemetry.
- The catalogue stores **unencrypted original documents, extracted text,
  embeddings, and historical versions**. Protect local storage, backups, and
  terminal output with appropriate permissions and disk encryption. There is
  no document-deletion command yet.
- Ingest only trusted files. Parser limits are not a complete sandbox.
- Keep Ollama on loopback; the application provides no API authentication.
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
