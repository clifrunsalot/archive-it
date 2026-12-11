"""Local browser UI for searching and asking questions about personal documents."""

import hashlib
import json
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock
from urllib.parse import parse_qs, urlsplit
from uuid import UUID, uuid4

import httpx
from ollama import ResponseError

from app_logging import LOGGER
from chatbot_tech_doc import (
    CHAT_MODEL, EMBEDDING_MODEL, REWRITE_MODEL, get_embeddings, get_llm,
)
from document_cancellation import RequestCancelled, check_cancelled, request_cancellation
from document_library import DocumentLibrary, DocumentQueryError, ExtractionError
from document_progress import progress_callback, report_progress
from document_prepared import prepare_notes
from document_query import QuerySession, get_planner, render_answer
from document_search import AnswerResult, DocumentSearch
from document_synthesis import synthesize
from document_vision import MAX_VISION_PAGES, page_count, render_pages, stored_original, visual_review
from medical_model import MEDICAL_MODEL, MEDICAL_NOTICE

MAX_REQUEST_BYTES = 32768
MODELS = (CHAT_MODEL, REWRITE_MODEL, MEDICAL_MODEL)
MODEL_DESCRIPTIONS = {
    CHAT_MODEL: "Default for general document questions, summaries, and comparisons.",
    REWRITE_MODEL: "Smaller general-purpose option for document questions and structured extraction.",
    MEDICAL_MODEL: "Experimental lab-report extraction and explanation; not diagnosis or treatment. Requires clinician review.",
}
ACTIONS = ("ask", "search", "summarize", "compare", "index", "prepare", "process_all", "process_selected",
           "visual_review", "add_folder", "remove_folder", "refresh_folders", "import_file", "choose_folder")
FORMATS = ("prose", "list", "ascii_table", "csv")
FOLDER_DIALOG_SCRIPT = """
tell application "Finder" to activate
try
    return POSIX path of (choose folder with prompt "Choose a document folder")
on error number -128
    return ""
end try
"""


def choose_local_folder() -> str | None:
    if sys.platform != "darwin":
        raise DocumentQueryError("The folder chooser is available on macOS only; enter a local folder path.")
    try:
        result = subprocess.run(
            ["/usr/bin/osascript", "-e", FOLDER_DIALOG_SCRIPT],
            capture_output=True, text=True, timeout=600, check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise DocumentQueryError("Folder selection timed out. Try again.") from error
    except OSError as error:
        LOGGER.warning("Could not start the macOS folder chooser: %s", type(error).__name__)
        raise DocumentQueryError("Could not open the macOS folder chooser. Check application logs.") from error
    if result.returncode:
        LOGGER.warning("macOS folder chooser failed with status %d", result.returncode)
        raise DocumentQueryError(
            "The macOS folder chooser failed. Check macOS Automation permissions and application logs."
        )
    return result.stdout.rstrip("\n") or None

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Archive It — Document questions</title>
<style>
:root { color-scheme: light; font: 15px/1.5 system-ui, sans-serif; color: #26362c; background: #f5f6f2; }
[hidden] { display: none !important; }
* { box-sizing: border-box; }
body { margin: 0; overflow-wrap: anywhere; }
.app { display: grid; grid-template-columns: 248px minmax(0, 1fr); min-height: 100vh; }
.sidebar { position: sticky; top: 0; height: 100vh; padding: 28px 16px; background: #1d3129; color: #e8eee8; }
.brand { padding: 0 12px 24px; font-size: 19px; font-weight: 750; letter-spacing: -.03em; }
.brand small { display: block; color: #a7baac; font-size: 11px; font-weight: 500; letter-spacing: .03em; }
.nav-heading { margin: 20px 12px 8px; color: #a5b8a9; font-size: 11px; font-weight: 750; letter-spacing: .1em; text-transform: uppercase; }
.nav-item { display: block; width: 100%; padding: 10px 12px; border: 0; border-radius: 7px; color: #c5d3c8; background: transparent; text-align: left; }
.nav-item:hover { background: #30483b; }
.nav-item[aria-current="page"] { color: white; background: #395648; font-weight: 650; }
.nav-icon { display: inline-block; width: 28px; color: #b7cdb5; }
.mobile-bar { display: none; }
main, form, section { min-width: 0; }
.topbar { display: flex; justify-content: space-between; align-items: center; gap: 1rem; min-height: 66px; padding: 0 3rem; border-bottom: 1px solid #e1e6de; background: #fbfcf9; }
.crumb { color: #718077; font-size: 13px; }
.local-badge { color: #52775b; font-size: 12px; font-weight: 650; }
.content { max-width: 1250px; margin: auto; padding: 2rem 3rem 5rem; }
h1 { margin: .15rem 0 .4rem; font-size: clamp(26px, 3vw, 33px); line-height: 1.2; letter-spacing: -.04em; }
h2 { margin: 0 0 .5rem; font-size: 17px; }
h3 { font-size: 15px; }
.eyebrow { margin: 0; color: #718779; font-size: 11px; font-weight: 750; letter-spacing: .1em; text-transform: uppercase; }
.note { color: #66776b; font-size: 13px; font-weight: 400; }
.page-intro { margin: 0 0 1.5rem; }
.card { margin: 0 0 1.25rem; padding: 1.4rem; border: 1px solid #e0e6dd; border-radius: 11px; background: white; box-shadow: 0 2px 6px #203c2a08; }
.workspace-grid { display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(240px, .75fr); gap: 1.25rem; align-items: start; }
.workspace-grid > * { min-width: 0; }
.tip { padding: 1rem; border-radius: 8px; color: #526b59; background: #edf4eb; font-size: 13px; }
.selected-list { padding-left: 1.2rem; }
.selected-list li { margin: .5rem 0; }
.row { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 210px), 1fr)); gap: 1rem; }
label { display: grid; min-width: 0; gap: .35rem; margin-bottom: 1rem; color: #46564b; font-size: 13px; font-weight: 650; }
.checkbox-label { display: flex; align-items: flex-start; }
.checkbox-label input { margin: .4rem .5rem 0 0; }
select, textarea, input, button { font: inherit; min-width: 0; max-width: 100%; }
select, textarea, input:not([type="checkbox"]) { width: 100%; padding: .7rem; border: 1px solid #d5dfd4; border-radius: 7px; color: #35443a; background: white; }
select[multiple] { min-height: 12rem; }
textarea { min-height: 8rem; resize: vertical; }
button { cursor: pointer; white-space: normal; }
button:focus-visible, input:focus-visible, select:focus-visible, textarea:focus-visible, summary:focus-visible { outline: 3px solid #7fa998; outline-offset: 2px; }
.button { padding: .65rem .9rem; border: 1px solid #d6e0d5; border-radius: 7px; color: #3c5042; background: white; font-size: 13px; font-weight: 650; }
.button:hover:not(:disabled) { background: #f0f5ef; }
.button.primary { border-color: #315d46; color: white; background: #315d46; }
.button:disabled { opacity: .5; cursor: not-allowed; }
.buttons { display: flex; flex-wrap: wrap; gap: .65rem; margin-bottom: 1rem; }
.scope { display: flex; align-items: center; justify-content: space-between; gap: 1rem; margin-bottom: 1.25rem; padding: .8rem 1rem; border: 1px solid #e4ebe1; border-radius: 8px; background: #f8faf6; }
.scope strong { display: block; font-size: 13px; }
.link-button { padding: 0; border: 0; color: #527d5e; background: transparent; font-size: 13px; font-weight: 700; }
.link-button:hover { text-decoration: underline; }
.activity { position: sticky; top: 0; z-index: 2; display: flex; align-items: center; gap: 1rem; margin: 0 0 1.5rem; padding: .65rem 1rem; border: 1px solid #dce5da; border-radius: 8px; background: #f8fbf6; }
#status { flex: 1; min-height: 1.5rem; margin: 0; font-size: 13px; }
#result { white-space: pre-wrap; overflow-wrap: anywhere; }
#result:empty { display: none; }
#result pre { white-space: pre-wrap; overflow-wrap: anywhere; max-width: 100%; }
#result pre { font: inherit; }
.page-preview { max-width: 100%; height: auto; }
.turn { margin: 0; }
.source { border-left: 3px solid #a8c3a6; margin: .75rem 0; padding-left: .75rem; }
.warning { color: #895000; }
details { margin: 1rem 0; }
summary { cursor: pointer; color: #526b59; font-weight: 650; }
#processing-status { padding-left: 1.25rem; }
#processing-status li { margin: .5rem 0; }
.document-choice { display: flex; align-items: flex-start; gap: .75rem; margin: 0; padding: .85rem 0; border-top: 1px solid #edf0ec; }
.document-choice input { margin-top: .2rem; accent-color: #315d46; }
.document-choice span { display: grid; gap: .15rem; overflow-wrap: anywhere; }
.document-choice input:disabled + span { opacity: .6; }
@media (max-width: 900px) { .workspace-grid { grid-template-columns: 1fr; } }
@media (max-width: 700px) {
  .app { display: block; }
  .mobile-bar { position: sticky; top: 0; z-index: 4; display: flex; justify-content: space-between; align-items: center; padding: .7rem 1rem; color: white; background: #1d3129; }
  .mobile-bar button { padding: .4rem .7rem; border: 1px solid #657b69; border-radius: 6px; color: white; background: transparent; }
  .sidebar { display: none; position: relative; height: auto; padding: .5rem 1rem 1rem; }
  .sidebar.open { display: block; }
  .sidebar .brand { display: none; }
  .topbar { min-height: 52px; padding: 0 1.25rem; }
  .content { padding: 1.5rem 1.25rem 4rem; }
  .activity { top: 52px; }
}
</style>
</head>
<body>
<div class="mobile-bar"><strong>Archive It</strong><button id="menu-button" type="button" aria-controls="sidebar" aria-expanded="false">Menu</button></div>
<div class="app">
<aside id="sidebar" class="sidebar">
  <div class="brand">◧ &nbsp; Archive It<small>YOUR LOCAL DOCUMENT LIBRARY</small></div>
  <nav aria-label="Main navigation">
    <p class="nav-heading">Library</p>
    <button class="nav-item" type="button" data-page="documents"><span class="nav-icon" aria-hidden="true">▤</span>Documents</button>
    <button class="nav-item" type="button" data-page="import"><span class="nav-icon" aria-hidden="true">＋</span>Import</button>
    <button class="nav-item" type="button" data-page="processing"><span class="nav-icon" aria-hidden="true">◫</span>Processing</button>
    <p class="nav-heading">Ask</p>
    <button class="nav-item" type="button" data-page="ask" aria-current="page"><span class="nav-icon" aria-hidden="true">◌</span>Ask &amp; search</button>
    <button class="nav-item" type="button" data-page="synthesis"><span class="nav-icon" aria-hidden="true">▧</span>Summarize &amp; compare</button>
    <button class="nav-item" type="button" data-page="visual"><span class="nav-icon" aria-hidden="true">▣</span>Visual review</button>
  </nav>
</aside>
<main>
<div class="topbar"><span class="crumb" id="breadcrumb">Ask / Ask &amp; search</span><span class="local-badge">Local document library</span></div>
<div class="content">
  <div class="activity"><p id="status" role="status" aria-live="polite">Ready. Verify important results against the source.</p><button class="button" id="cancel" type="button" disabled>Cancel request</button></div>
  <form id="query-form" novalidate>
    <section data-view="documents" hidden aria-labelledby="documents-heading">
      <p class="eyebrow">Library</p><h1 id="documents-heading" tabindex="-1">Documents</h1>
      <p class="note page-intro">Choose the documents to use for questions and processing.</p>
      <div class="card">
        <h2>Choose documents</h2>
        <select id="documents" name="document_ids" multiple hidden aria-label="Selected documents"></select>
        <div id="document-choices"></div>
        <p class="note">Unavailable documents cannot be selected. Selection is shared across workspaces.</p>
        <div class="buttons"><button class="button primary" type="button" data-go="ask">Ask about selected documents</button><button class="button" type="button" data-go="processing">Process documents</button></div>
      </div>
    </section>
    <section data-view="import" hidden aria-labelledby="folders-heading">
      <p class="eyebrow">Library</p><h1 id="folders-heading" tabindex="-1">Import documents</h1>
      <p class="note page-intro">Add individual files or keep a local folder in your library.</p>
      <div class="card"><h2>Saved folders</h2>
        <p class="note">Only immediate files are imported; subfolders are not scanned. Saved folders are refreshed before bulk processing. Removing a folder does not delete documents or files.</p>
        <div class="row">
          <label for="folder-path">Local folder path<input id="folder-path" type="text" autocomplete="off" placeholder="/path/to/documents"></label>
          <label for="folders">Saved folders<select id="folders"></select></label>
        </div>
        <div class="buttons"><button class="button" id="browse-folder" type="button">Browse folders</button><button class="button primary" id="add-folder" type="button">Save folder</button><button class="button" id="remove-folder" type="button">Remove selected folder</button><button class="button" id="refresh-folders" type="button">Refresh folders</button></div>
      </div>
      <div class="card"><h2>Import a file</h2>
        <label for="file-path">Absolute file path<input id="file-path" type="text" autocomplete="off" placeholder="/path/to/document.pdf"></label>
        <button class="button" id="import-file" type="button">Import file</button>
        <p class="note">To refresh an individually imported file, import it again or save its containing folder.</p>
      </div>
    </section>
    <section data-view="processing" hidden aria-labelledby="processing-heading">
      <p class="eyebrow">Library</p><h1 id="processing-heading" tabindex="-1">Processing</h1>
      <p class="note page-intro">Build search indexes and prepare optional notes for your documents.</p>
      <div class="scope"><div><strong>Document selection</strong><span class="note scope-summary"></span></div><button class="link-button" type="button" data-go="documents">Change selection →</button></div>
      <div class="workspace-grid"><div class="card" data-controls-slot="processing"></div>
      <aside class="card"><h2>Document processing status</h2>
        <p class="note">Status describes saved catalogue versions, not unscanned folder changes. Saved indexes and notes are checked for compatibility when processing runs.</p>
        <ul id="processing-status"></ul>
      </aside></div>
    </section>
    <section data-view="ask" aria-labelledby="ask-heading">
      <p class="eyebrow">Ask your documents</p><h1 id="ask-heading" tabindex="-1">What would you like to know?</h1>
      <p class="note page-intro">Ask a question or find a passage in your selected documents.</p>
      <div class="scope"><div><strong>Document selection</strong><span class="note scope-summary"></span></div><button class="link-button" type="button" data-go="documents">Change selection →</button></div>
      <div class="workspace-grid"><div class="card" data-controls-slot="ask">
        <div id="shared-controls">
          <label for="action" id="action-label">Action
              <select id="action" name="action" aria-describedby="action-description">
                <option value="ask" title="Answer a question using the selected documents.">Ask a question</option>
                <option value="search" title="Find relevant passages without generating an answer; requires indexing.">Search passages</option>
                <option value="summarize" title="Summarize the extracted text of the selected documents.">Summarize selected documents</option>
                <option value="compare" title="Compare extracted content across at least two selected documents.">Compare selected documents</option>
                <option value="index" title="Build or update the search index for the selected documents.">Index selected documents</option>
                <option value="prepare" title="Prepare reusable source-linked candidate notes for focused questions. Index documents separately first.">Prepare notes</option>
                <option value="visual_review" title="Review selected page images using a qualified vision model; verify its interpretation.">Visual review of selected pages</option>
              </select><span class="note" id="action-description" aria-live="polite"></span>
          </label>
          <label for="pages" id="pages-label" hidden>Pages (ranges or numbers, comma-separated)
            <input id="pages" name="pages" placeholder="1-5, 8">
            <span class="note">A benchmark-qualified model reviews one PDF or single-frame image. Images are page 1.</span>
            <span class="note" id="page-count" aria-live="polite"></span>
          </label>
          <label for="question" id="question-label">Question or request
            <textarea id="question" name="question" maxlength="2000" placeholder="Ask something about the selected document(s)..."></textarea>
          </label>
          <div class="row">
            <label for="model" id="model-label">Answer / preparation model
              <select id="model" name="model" aria-describedby="model-description"></select>
              <span class="note" id="model-description" aria-live="polite"></span>
            </label>
            <label for="format" id="format-label">Answer format
              <select id="format" name="presentation" aria-describedby="format-description">
                <option value="prose" title="Display the answer as readable prose with sources and coverage.">Prose</option>
                <option value="list" title="Display the answer, sources, and coverage as list items.">List</option>
                <option value="ascii_table" title="Display the answer, sources, and coverage in a plain-text table.">ASCII table</option>
                <option value="csv" title="Display the answer, sources, and coverage as comma-separated Type and Content rows.">CSV</option>
              </select><span class="note" id="format-description" aria-live="polite"></span>
            </label>
          </div>
          <p id="medical-notice" class="warning" hidden></p>
          <details id="advanced-options"><summary>Advanced options</summary>
            <label for="time-budget" id="time-budget-label" hidden>Synthesis time budget (seconds)
              <input id="time-budget" type="number" min="30" max="7200" step="1" value="600">
              <span class="note">Applies to summaries, comparisons, and note preparation. Resume uses a fresh budget.</span>
            </label>
            <label class="checkbox-label" for="use-prepared" id="use-prepared-label"><input id="use-prepared" type="checkbox">
              <span>Use prepared notes for a focused answer (experimental, non-exhaustive)<br><span class="note">Requires indexing and preparation with the selected model. Results can omit relevant text; verify sources.</span></span>
            </label>
            <label class="checkbox-label" for="fresh-synthesis" id="fresh-synthesis-label" hidden><input id="fresh-synthesis" type="checkbox">
              <span>Start from scratch<br><span class="note">Do not reuse or save synthesis checkpoints for this run. Existing checkpoints are preserved.</span></span>
            </label>
            <label class="checkbox-label" for="log-prompts"><input id="log-prompts" name="log_prompts" type="checkbox">
              <span>Log model request and response JSON for this query<br><span class="note">Includes your question, document excerpts, and model responses in the application log.</span></span>
            </label>
          </details>
          <div class="buttons"><button class="button primary" id="submit" type="submit">Run</button><button class="button" id="reset-fields" type="button">Reset fields</button></div>
          <div id="batch-controls" hidden>
            <h2>Index and prepare in batches</h2>
            <label for="bulk-budget">Batch note-preparation budget per document (seconds)
              <input id="bulk-budget" type="number" min="30" max="7200" step="1" value="600">
              <span class="note">Both batch buttons use the selected model. Existing current indexes and notes are reused; unavailable documents are reported. This may take a long time.</span>
            </label>
            <div class="buttons"><button class="button" id="process-all" type="submit">Index and prepare all documents</button><button class="button" id="process-selected" type="submit">Index and prepare selected documents</button></div>
          </div>
        </div>
      </div>
      <aside><div class="card"><h2>Selected documents</h2><ul class="selected-list" id="selected-list"></ul><button class="link-button" type="button" data-go="documents">Manage selection →</button></div><div class="tip"><strong>A note on accuracy</strong><br>Answers can miss context or contain mistakes. Check important information against the original documents.</div></aside></div>
    </section>
    <section data-view="synthesis" hidden aria-labelledby="synthesis-heading">
      <p class="eyebrow">Ask your documents</p><h1 id="synthesis-heading" tabindex="-1">Summarize &amp; compare</h1>
      <p class="note page-intro">Explore the extracted content of your selected documents.</p>
      <div class="scope"><div><strong>Document selection</strong><span class="note scope-summary"></span></div><button class="link-button" type="button" data-go="documents">Change selection →</button></div>
      <div class="workspace-grid"><div class="card" data-controls-slot="synthesis"></div>
        <aside class="tip"><strong>Take your time</strong><br>Long documents can take time to process. Progress and cancellation remain available as you navigate.</aside></div>
    </section>
    <section data-view="visual" hidden aria-labelledby="visual-heading">
      <p class="eyebrow">Ask your documents</p><h1 id="visual-heading" tabindex="-1">Visual review</h1>
      <p class="note page-intro">Review original page images with a qualified local vision model. Interpretations are unverified; compare them with the displayed pages.</p>
      <div class="scope"><div><strong>Document selection</strong><span class="note scope-summary"></span></div><button class="link-button" type="button" data-go="documents">Change selection →</button></div>
      <div class="workspace-grid"><div class="card" data-controls-slot="visual"></div>
        <aside class="tip"><strong>Verify what you see</strong><br>Visual review uses the stored original page images, not extracted text. The model's interpretation may be incorrect.</aside></div>
    </section>
  </form>
  <section id="result" class="card" aria-live="polite" aria-label="Latest result"></section>
</div>
</main>
</div>
<script>
"use strict";
const form = document.querySelector("#query-form");
const statusNode = document.querySelector("#status");
const resultNode = document.querySelector("#result");
const submitButton = document.querySelector("#submit");
const processAllButton = document.querySelector("#process-all");
const processSelectedButton = document.querySelector("#process-selected");
const bulkBudgetNode = document.querySelector("#bulk-budget");
const cancelButton = document.querySelector("#cancel");
const resetButton = document.querySelector("#reset-fields");
const documentsNode = document.querySelector("#documents");
const actionNode = document.querySelector("#action");
const questionNode = document.querySelector("#question");
const modelNode = document.querySelector("#model");
const formatNode = document.querySelector("#format");
const medicalNoticeNode = document.querySelector("#medical-notice");
const logPromptsNode = document.querySelector("#log-prompts");
const pagesNode = document.querySelector("#pages");
const pagesLabel = document.querySelector("#pages-label");
const pageCountNode = document.querySelector("#page-count");
const formatLabel = document.querySelector("#format-label");
const timeBudgetNode = document.querySelector("#time-budget");
const timeBudgetLabel = document.querySelector("#time-budget-label");
const freshSynthesisNode = document.querySelector("#fresh-synthesis");
const freshSynthesisLabel = document.querySelector("#fresh-synthesis-label");
const usePreparedNode = document.querySelector("#use-prepared");
const usePreparedLabel = document.querySelector("#use-prepared-label");
const folderPathNode = document.querySelector("#folder-path");
const foldersNode = document.querySelector("#folders");
const addFolderButton = document.querySelector("#add-folder");
const browseFolderButton = document.querySelector("#browse-folder");
const removeFolderButton = document.querySelector("#remove-folder");
const refreshFoldersButton = document.querySelector("#refresh-folders");
const processingStatusNode = document.querySelector("#processing-status");
const filePathNode = document.querySelector("#file-path");
const importFileButton = document.querySelector("#import-file");
const sharedControls = document.querySelector("#shared-controls");
const sidebar = document.querySelector("#sidebar");
const menuButton = document.querySelector("#menu-button");
let documentOptions = [];
let optionsLoaded = false;
function updateDescription(select, description) {
  const text = select.selectedOptions[0]?.title || "";
  select.title = text;
  description.textContent = text;
}
for (const [select, id] of [[actionNode, "action-description"],
                            [modelNode, "model-description"],
                            [formatNode, "format-description"]]) {
  const description = document.getElementById(id);
  select.addEventListener("change", () => updateDescription(select, description));
  updateDescription(select, description);
}
let pageRequest = 0;
let pageEdit = 0;
let pageDocument = null;
let maxVisualPages = 0;
let activeRequest = null;
const requestStorageKey = "archive-it-active-request";

function finishTracking(request) {
  if (activeRequest !== request) return;
  clearInterval(request.progressTimer);
  sessionStorage.removeItem(requestStorageKey);
  activeRequest = null;
  submitButton.disabled = false;
  processAllButton.disabled = false;
  processSelectedButton.disabled = false;
  addFolderButton.disabled = false;
  browseFolderButton.disabled = false;
  removeFolderButton.disabled = false;
  refreshFoldersButton.disabled = false;
  importFileButton.disabled = false;
  resetButton.disabled = false;
  cancelButton.disabled = true;
}

async function pollProgress(request) {
  try {
    const response = await fetch(`/api/progress?request_id=${encodeURIComponent(request.id)}`);
    if (activeRequest !== request) return;
    if (response.status === 404) {
      if (request.detached) {
        finishTracking(request);
        statusNode.textContent = "The previous request is no longer active. If its result was not received, rerun the identical request to reuse checkpoints.";
        loadOptions().catch(error => {
          statusNode.textContent = error instanceof Error ? error.message : "Could not refresh document status.";
        });
      }
      return;
    }
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not read request progress.");
    if (activeRequest === request && !request.cancelling) {
      statusNode.textContent = request.detached
        ? `Reconnected to a running request. ${data.progress} You can cancel it.`
        : data.progress;
    }
  } catch (error) {
    if (activeRequest === request && !request.cancelling) {
      statusNode.textContent = error instanceof Error ? error.message : "Could not read request progress.";
    }
  }
}

function startTracking(request) {
  sessionStorage.setItem(requestStorageKey, request.id);
  activeRequest = request;
  submitButton.disabled = true;
  processAllButton.disabled = true;
  processSelectedButton.disabled = true;
  addFolderButton.disabled = true;
  browseFolderButton.disabled = true;
  removeFolderButton.disabled = true;
  refreshFoldersButton.disabled = true;
  importFileButton.disabled = true;
  resetButton.disabled = true;
  cancelButton.disabled = request.isPicker === true;
  request.progressTimer = setInterval(() => pollProgress(request), 1000);
}

pagesNode.addEventListener("input", () => { pageEdit++; });

async function updateVisualPages() {
  const request = ++pageRequest;
  if (actionNode.value !== "visual_review") return;
  const selected = [...documentsNode.selectedOptions];
  if (selected.length !== 1) {
    pagesNode.value = "";
    pageDocument = null;
    pageCountNode.textContent = "Select exactly one document for visual review.";
    return;
  }
  const id = selected[0].value;
  const changed = pageDocument !== id;
  if (changed) {
    pagesNode.value = "";
    pageDocument = null;
  }
  const edit = pageEdit;
  pageCountNode.textContent = "Determining page count...";
  try {
    const response = await fetch(`/api/visual-pages?document_id=${encodeURIComponent(id)}`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not determine page count.");
    if (request !== pageRequest) return;
    maxVisualPages = data.max_pages;
    pageCountNode.textContent = `Document has ${data.page_count} page(s). Select up to ${data.max_pages} per review.`;
    if (changed && edit === pageEdit) {
      pagesNode.value = data.page_count === 1 ? "1" : `1-${data.page_count}`;
    }
    pageDocument = id;
  } catch (error) {
    if (request !== pageRequest) return;
    pageDocument = null;
    pageCountNode.textContent = error instanceof Error ? error.message : "Could not determine page count.";
  }
}

modelNode.addEventListener("change", () => {
  medicalNoticeNode.hidden = actionNode.value === "visual_review"
    || modelNode.value !== medicalNoticeNode.dataset.model;
  renderProcessingStatus();
});

function updateQuestionRequirement() {
  questionNode.required = !["index", "prepare"].includes(actionNode.value);
  questionNode.disabled = !questionNode.required;
  document.querySelector("#question-label").hidden = !questionNode.required;
  const visual = actionNode.value === "visual_review";
  formatNode.disabled = ["index", "prepare"].includes(actionNode.value) || visual;
  formatLabel.hidden = visual || ["index", "prepare"].includes(actionNode.value);
  timeBudgetLabel.hidden = !["summarize", "compare", "prepare"].includes(actionNode.value);
  timeBudgetNode.disabled = timeBudgetLabel.hidden;
  freshSynthesisLabel.hidden = !["summarize", "compare"].includes(actionNode.value);
  freshSynthesisNode.disabled = freshSynthesisLabel.hidden;
  usePreparedLabel.hidden = actionNode.value !== "ask";
  usePreparedNode.disabled = usePreparedLabel.hidden;
  pagesLabel.hidden = !visual;
  pagesNode.required = visual;
  pagesNode.disabled = !visual;
  const promptLoggingSupported = ["ask", "summarize", "compare", "prepare"].includes(actionNode.value);
  logPromptsNode.disabled = !promptLoggingSupported;
  logPromptsNode.parentElement.hidden = !promptLoggingSupported;
  if (!promptLoggingSupported) logPromptsNode.checked = false;
  document.querySelector("#advanced-options").hidden = !promptLoggingSupported
    && timeBudgetLabel.hidden && freshSynthesisLabel.hidden && usePreparedLabel.hidden;
  medicalNoticeNode.hidden = visual || modelNode.value !== medicalNoticeNode.dataset.model;
}
actionNode.addEventListener("change", updateQuestionRequirement);
actionNode.addEventListener("change", updateVisualPages);
documentsNode.addEventListener("change", updateVisualPages);
updateQuestionRequirement();

const pageActions = {
  ask: ["ask", "search"],
  synthesis: ["summarize", "compare"],
  processing: ["index", "prepare"],
  visual: ["visual_review"]
};
const pageLabels = {
  documents: "Library / Documents", import: "Library / Import",
  processing: "Library / Processing", ask: "Ask / Ask & search",
  synthesis: "Ask / Summarize & compare", visual: "Ask / Visual review"
};
const selectedActions = {ask: "ask", synthesis: "summarize", processing: "index", visual: "visual_review"};
let currentPage = "ask";

function updateScope() {
  const selectedIds = new Set([...documentsNode.selectedOptions].map(option => option.value));
  const names = documentOptions.filter(entry => selectedIds.has(entry.id)).map(entry => entry.filename);
  const summary = names.length ? `${names.length} selected: ${names.join(", ")}` : "No documents selected.";
  for (const node of document.querySelectorAll(".scope-summary")) node.textContent = summary;
  const selectedList = document.querySelector("#selected-list");
  selectedList.replaceChildren();
  for (const name of names) addText(selectedList, "li", name);
  if (!names.length) addText(selectedList, "li", "No documents selected.");
  for (const checkbox of document.querySelectorAll("#document-choices input")) {
    checkbox.checked = selectedIds.has(checkbox.value);
  }
}

function navigate(page, focus = true) {
  if (!Object.hasOwn(pageLabels, page)) return;
  currentPage = page;
  for (const view of document.querySelectorAll("[data-view]")) {
    view.hidden = view.dataset.view !== page;
  }
  for (const item of document.querySelectorAll("[data-page]")) {
    if (item.dataset.page === page) item.setAttribute("aria-current", "page");
    else item.removeAttribute("aria-current");
  }
  document.querySelector("#breadcrumb").textContent = pageLabels[page];
  if (pageActions[page]) {
    document.querySelector(`[data-controls-slot="${page}"]`).append(sharedControls);
    for (const option of actionNode.options) {
      option.hidden = !pageActions[page].includes(option.value);
      option.disabled = option.hidden;
    }
    actionNode.value = selectedActions[page];
    document.querySelector("#action-label").hidden = page === "visual";
    document.querySelector("#model-label").hidden = page === "visual";
    document.querySelector("#batch-controls").hidden = page !== "processing";
    actionNode.dispatchEvent(new Event("change"));
  }
  sidebar.classList.remove("open");
  menuButton.setAttribute("aria-expanded", "false");
  if (focus) document.querySelector(`[data-view="${page}"] h1`).focus();
}

for (const item of document.querySelectorAll("[data-page]")) {
  item.addEventListener("click", () => navigate(item.dataset.page));
}
for (const item of document.querySelectorAll("[data-go]")) {
  item.addEventListener("click", () => navigate(item.dataset.go));
}
menuButton.addEventListener("click", () => {
  const open = sidebar.classList.toggle("open");
  menuButton.setAttribute("aria-expanded", String(open));
});
actionNode.addEventListener("change", () => {
  if (pageActions[currentPage]?.includes(actionNode.value)) selectedActions[currentPage] = actionNode.value;
});
documentsNode.addEventListener("change", updateScope);

function addText(parent, tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  parent.append(node);
  return node;
}

function renderDocumentChoices() {
  const choices = document.querySelector("#document-choices");
  choices.replaceChildren();
  for (const entry of documentOptions) {
    const label = document.createElement("label");
    label.className = "document-choice";
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = entry.id;
    checkbox.disabled = !entry.available;
    checkbox.addEventListener("change", () => {
      const option = [...documentsNode.options].find(item => item.value === entry.id);
      option.selected = checkbox.checked;
      documentsNode.dispatchEvent(new Event("change"));
    });
    const text = document.createElement("span");
    addText(text, "strong", entry.filename);
    const review = entry.quality && entry.quality.issues.length ? " · review needed" : "";
    addText(text, "span", entry.available ? `${entry.extraction_status}${review}` : "No successfully extracted version", "note");
    label.append(checkbox, text);
    choices.append(label);
  }
  if (!documentOptions.length) addText(choices, "p", "No documents in the catalogue. Import a file or refresh a saved folder.", "note");
}

function renderProcessingStatus() {
  processingStatusNode.replaceChildren();
  for (const entry of documentOptions) {
    const index = entry.processing.index_saved ? "saved" : "not indexed";
    const notes = entry.processing.note_models.includes(modelNode.value) ? "saved" : "not saved";
    const extraction = entry.extraction_status;
    const latest = entry.latest_attempt_status === "failed"
      ? `; latest import failed: ${entry.latest_attempt_reason}` : "";
    const details = entry.available
      ? `extraction: ${extraction}; index: ${index}; notes for ${modelNode.value}: ${notes}`
      : "no successfully extracted version";
    addText(processingStatusNode, "li", `${entry.filename}: ${details}${latest}`);
  }
  if (!documentOptions.length) addText(processingStatusNode, "li", "No documents in the catalogue.");
}

async function loadOptions() {
  const selectedDocuments = new Set([...documentsNode.selectedOptions].map(option => option.value));
  const selectedModel = modelNode.value;
  const selectedFolder = foldersNode.value;
  const response = await fetch("/api/options", {headers: {"Accept": "application/json"}});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Could not load document options.");
  medicalNoticeNode.textContent = data.medical_notice;
  medicalNoticeNode.dataset.model = data.medical_model;
  documentOptions = data.documents;
  documentsNode.replaceChildren();
  modelNode.replaceChildren();
  foldersNode.replaceChildren();
  for (const documentEntry of data.documents) {
    const option = document.createElement("option");
    option.value = documentEntry.id;
    const reviewNote = documentEntry.quality && documentEntry.quality.issues.length
      ? " · review needed" : "";
    option.textContent = `${documentEntry.filename} — ${documentEntry.extraction_status}${reviewNote}`;
    option.title = documentEntry.available
      ? `Select ${documentEntry.filename}. Extraction status: ${documentEntry.extraction_status}${reviewNote}.`
      : `${documentEntry.filename} is unavailable for selection.`;
    option.disabled = !documentEntry.available;
    option.selected = selectedDocuments.has(documentEntry.id) && documentEntry.available;
    documentsNode.append(option);
  }
  for (const model of data.models) {
    const option = document.createElement("option");
    option.value = model;
    option.textContent = model;
    option.title = data.model_descriptions[model];
    modelNode.append(option);
  }
  if (selectedModel && data.models.includes(selectedModel)) modelNode.value = selectedModel;
  for (const folder of data.folders) {
    const option = document.createElement("option");
    option.value = folder;
    option.textContent = folder;
    foldersNode.append(option);
  }
  if (data.folders.includes(selectedFolder)) foldersNode.value = selectedFolder;
  updateDescription(modelNode, document.getElementById("model-description"));
  if (!optionsLoaded && !documentsNode.selectedOptions.length && data.documents.some(item => item.available)) {
    const first = [...documentsNode.options].find(item => !item.disabled);
    first.selected = true;
  }
  optionsLoaded = true;
  renderDocumentChoices();
  updateScope();
  medicalNoticeNode.hidden = actionNode.value === "visual_review"
    || modelNode.value !== medicalNoticeNode.dataset.model;
  renderProcessingStatus();
  await updateVisualPages();
}

async function manageFolders(action) {
  if (activeRequest) return;
  const folder = action === "add_folder" ? folderPathNode.value : foldersNode.value;
  const file = filePathNode.value.trim();
  if ((action === "import_file" && !file)
      || (["add_folder", "remove_folder"].includes(action) && !folder)) {
    statusNode.textContent = action === "import_file" ? "Enter a local file path."
      : action === "add_folder" ? "Enter a local folder path." : "Select a saved folder.";
    return;
  }
  const payload = {
    document_ids: [], action, model: modelNode.value, presentation: "prose", question: ""
  };
  if (["add_folder", "remove_folder"].includes(action)) payload.folder = folder;
  if (action === "import_file") payload.file = file;
  const request = {id: crypto.randomUUID(), cancelling: false, detached: false,
    isPicker: action === "choose_folder"};
  startTracking(request);
  let responseReceived = false;
  statusNode.textContent = action === "choose_folder"
    ? "Choose or cancel in the macOS folder dialog." : "Working locally...";
  try {
    const response = await fetch("/api/query", {
      method: "POST",
      headers: {"Content-Type": "application/json", "Accept": "application/json",
        "X-Archive-It-Request": "1", "X-Archive-It-Request-Id": request.id},
      body: JSON.stringify(payload)
    });
    responseReceived = true;
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Folder operation failed.");
    if (action === "choose_folder" && data.folder !== null) folderPathNode.value = data.folder;
    if (action === "add_folder") folderPathNode.value = "";
    if (action === "import_file") filePathNode.value = "";
    await loadOptions();
    if (action === "refresh_folders") {
      resultNode.replaceChildren();
      addText(resultNode, "h2", "Folder refresh results");
      addText(resultNode, "pre", data.formatted);
    }
    statusNode.textContent = data.coverage.failed_refreshes
      ? "Folder refresh completed with errors. Review the results."
      : action === "add_folder" ? "Folder saved. Refresh folders to import its documents."
      : action === "remove_folder" ? "Folder removed; files and catalogue documents were not deleted."
      : action === "import_file" ? "File imported."
      : action === "choose_folder" ? (data.folder === null
        ? "Folder selection cancelled." : "Folder selected. Choose Save folder to add it.")
      : "Folder refresh complete.";
  } catch (error) {
    if (responseReceived) {
      const message = error instanceof Error ? error.message : "Folder operation failed.";
      try {
        await loadOptions();
        statusNode.textContent = message;
      } catch (refreshError) {
        const detail = refreshError instanceof Error ? refreshError.message : "Could not refresh document status.";
        statusNode.textContent = `${message} ${detail}`;
      }
    } else {
      request.detached = true;
      statusNode.textContent = "Connection lost. Checking whether the request is still running.";
      void pollProgress(request);
    }
  } finally {
    if (responseReceived) finishTracking(request);
  }
}
addFolderButton.addEventListener("click", () => manageFolders("add_folder"));
browseFolderButton.addEventListener("click", () => manageFolders("choose_folder"));
removeFolderButton.addEventListener("click", () => manageFolders("remove_folder"));
refreshFoldersButton.addEventListener("click", () => manageFolders("refresh_folders"));
importFileButton.addEventListener("click", () => manageFolders("import_file"));

cancelButton.addEventListener("click", async () => {
  const request = activeRequest;
  if (!request) return;
  cancelButton.disabled = true;
  request.cancelling = true;
  statusNode.textContent = "Requesting cancellation...";
  try {
    const response = await fetch("/api/cancel", {
      method: "POST",
      headers: {"Content-Type": "application/json", "X-Archive-It-Request": "1"},
      body: JSON.stringify({request_id: request.id})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not request cancellation.");
    if (activeRequest === request) {
      statusNode.textContent = "Cancellation requested; waiting for the current safe stopping point.";
    }
  } catch (error) {
    if (activeRequest === request) {
      request.cancelling = false;
      statusNode.textContent = error instanceof Error ? error.message : "Could not request cancellation.";
      cancelButton.disabled = false;
    }
  }
});

resetButton.addEventListener("click", () => {
  if (activeRequest) return;
  const folderPath = folderPathNode.value;
  const folder = foldersNode.value;
  const filePath = filePathNode.value;
  form.reset();
  folderPathNode.value = folderPath;
  foldersNode.value = folder;
  filePathNode.value = filePath;
  for (const option of documentsNode.options) option.selected = false;
  const first = [...documentsNode.options].find(option => !option.disabled);
  if (first) first.selected = true;
  if (modelNode.options.length) modelNode.selectedIndex = 0;
  pageDocument = null;
  pageEdit++;
  maxVisualPages = 0;
  pageCountNode.textContent = "";
  for (const page of Object.keys(pageActions)) selectedActions[page] = pageActions[page][0];
  navigate(currentPage, false);
  for (const select of [modelNode, formatNode]) {
    select.dispatchEvent(new Event("change"));
  }
  updateScope();
  statusNode.textContent = "Fields reset. The previous result and conversation remain.";
});

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (activeRequest || !pageActions[currentPage]) return;
  statusNode.textContent = "Working locally...";
  const processAll = event.submitter === processAllButton;
  const processSelected = event.submitter === processSelectedButton;
  const payload = {
    document_ids: processAll ? [] : [...documentsNode.selectedOptions].map(option => option.value),
    action: processAll ? "process_all" : processSelected ? "process_selected" : document.querySelector("#action").value,
    model: document.querySelector("#model").value,
    presentation: document.querySelector("#format").value,
    question: document.querySelector("#question").value,
    log_prompts: logPromptsNode.checked
  };
  if (!processAll && !payload.document_ids.length) {
    statusNode.textContent = "Select at least one document in Documents.";
    return;
  }
  if (processAll || processSelected) {
    if (processSelected && !payload.document_ids.length) {
      statusNode.textContent = "Select at least one document.";
      return;
    }
    const seconds = Number(bulkBudgetNode.value);
    if (!Number.isInteger(seconds) || seconds < 30 || seconds > 7200) {
      statusNode.textContent = "Enter a per-document preparation budget between 30 and 7200 seconds.";
      return;
    }
    payload.max_seconds = seconds;
    payload.question = "";
    payload.presentation = "prose";
  }
  if (["summarize", "compare", "prepare"].includes(payload.action)) {
    const seconds = Number(timeBudgetNode.value);
    if (!Number.isInteger(seconds) || seconds < 30 || seconds > 7200) {
      statusNode.textContent = "Enter a synthesis time budget between 30 and 7200 seconds.";
      return;
    }
    payload.max_seconds = seconds;
    if (payload.action !== "prepare") payload.fresh = freshSynthesisNode.checked;
  }
  if (payload.action === "ask" && usePreparedNode.checked) payload.use_prepared_notes = true;
  if (payload.action === "visual_review") {
    const pages = [];
    for (const part of pagesNode.value.split(",")) {
      const match = part.trim().match(/^([1-9][0-9]*)(?:\\s*-\\s*([1-9][0-9]*))?$/);
      if (!match) {
        statusNode.textContent = "Enter page numbers or ranges, such as 1-5, 8.";
        return;
      }
      const start = Number(match[1]);
      const end = match[2] ? Number(match[2]) : start;
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || end < start
          || !maxVisualPages || end - start + 1 > maxVisualPages - pages.length) {
        statusNode.textContent = "Enter ascending page ranges within the per-review page limit.";
        return;
      }
      for (let page = start; page <= end; page++) pages.push(page);
    }
    payload.pages = pages;
    payload.presentation = "prose";
    statusNode.textContent = `Reviewing ${pages.length} page(s) locally; this may take a long time.`;
  }
  logPromptsNode.checked = false;
  if (!["index", "prepare", "process_all", "process_selected"].includes(payload.action) && !payload.question.trim()) {
    statusNode.textContent = "Enter a question or request.";
    return;
  }
  resultNode.replaceChildren();
  const request = {id: crypto.randomUUID(), cancelling: false, detached: false};
  startTracking(request);
  let responseReceived = false;
  try {
    const response = await fetch("/api/query", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-Archive-It-Request": "1",
        "X-Archive-It-Request-Id": request.id
      },
      body: JSON.stringify(payload)
    });
    responseReceived = true;
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "The request failed.");
    const turn = document.createElement("article");
    turn.className = "turn";
    addText(turn, "h2", payload.question.trim() ||
      (payload.action === "process_all" ? "Index and prepare all documents" :
       payload.action === "process_selected" ? "Index and prepare selected documents" :
       payload.action === "prepare" ? "Prepare notes" : "Index selected documents"));
    addText(turn, "p", `${payload.action} · ${data.coverage.model || payload.model}`);
    addText(turn, "pre", data.formatted);
    if (data.warnings.length) {
      addText(turn, "p", data.warnings.join("\\n"), "warning");
    }
    if (data.evidence.length) {
      addText(turn, "h3", "Evidence sources");
      for (const source of data.evidence) addText(turn, "p", source, "source");
    }
    if (data.previews) {
      addText(turn, "h3", "Original pages for verification");
      for (const preview of data.previews) {
        addText(turn, "h4", `Page ${preview.page}`);
        const image = document.createElement("img");
        image.className = "page-preview";
        image.loading = "lazy";
        image.alt = `Original document page ${preview.page}`;
        image.src = preview.url || `data:image/png;base64,${preview.image}`;
        image.addEventListener("error", () => {
          addText(turn, "p", `Could not load preview for page ${preview.page}; the stored version may have changed.`, "warning");
        });
        turn.append(image);
      }
    }
    addText(turn, "details", "");
    const details = turn.lastElementChild;
    addText(details, "summary", "Coverage details");
    addText(details, "pre", JSON.stringify(data.coverage, null, 2));
    resultNode.replaceChildren(turn);
    if (["index", "prepare", "process_all", "process_selected"].includes(payload.action)) await loadOptions();
    statusNode.textContent = data.coverage.failed_documents || data.coverage.unavailable_documents
      || data.coverage.failed_refreshes
      ? "Completed with errors or unavailable documents. Review the per-document results."
      : "Complete. Ask another question whenever you are ready.";
  } catch (error) {
    if (responseReceived) {
      statusNode.textContent = error instanceof Error ? error.message : "The request failed.";
    } else {
      request.detached = true;
      statusNode.textContent = "Connection lost. Checking whether the request is still running.";
      void pollProgress(request);
    }
  } finally {
    if (responseReceived) finishTracking(request);
  }
});

navigate("ask", false);
const savedRequestId = sessionStorage.getItem(requestStorageKey);
if (savedRequestId) {
  startTracking({id: savedRequestId, cancelling: false, detached: true});
}
loadOptions().catch(error => {
  statusNode.textContent = error instanceof Error ? error.message : "Could not load options.";
});
</script>
</body>
</html>
"""


class DocumentWebApp:
    """Own the single local query session and validate browser requests."""

    def __init__(
        self,
        library: DocumentLibrary,
        session_factory: Callable[[list[str], str], QuerySession] | None = None,
    ) -> None:
        self.library = library
        self.session_factory = session_factory or self._create_session
        self._session: QuerySession | None = None
        self._session_key: tuple[tuple[str, ...], str] | None = None
        with closing(self.library.connect()) as connection, connection:
            connection.execute("CREATE TABLE IF NOT EXISTS web_folders (path TEXT PRIMARY KEY)")

    def folders(self) -> list[str]:
        with closing(self.library.connect()) as connection:
            return [row["path"] for row in connection.execute("SELECT path FROM web_folders ORDER BY path")]

    def update_folder(self, action: str, folder: object) -> None:
        if not isinstance(folder, str) or not folder.strip() or len(folder) > 4096:
            raise DocumentQueryError("Enter an absolute local folder path.")
        path = Path(folder).expanduser()
        if not path.is_absolute():
            raise DocumentQueryError("Enter an absolute local folder path.")
        path = path.resolve()
        with closing(self.library.connect()) as connection, connection:
            if action == "add_folder":
                if not path.is_dir():
                    raise DocumentQueryError("Folder does not exist or cannot be accessed.")
                connection.execute("INSERT OR IGNORE INTO web_folders(path) VALUES (?)", (str(path),))
            else:
                cursor = connection.execute("DELETE FROM web_folders WHERE path=?", (str(path),))
                if cursor.rowcount != 1:
                    raise DocumentQueryError("Folder is not configured.")

    def refresh_folders(self, selected: set[str] | None = None) -> dict:
        results = []
        failed_documents = []
        failed_folders = []
        existing = {entry["id"]: entry for entry in self.library.list_documents()}
        for folder in self.folders():
            check_cancelled()
            if selected is not None and not any(
                identifier in selected and str(Path(entry["source_path"]).parent) == folder
                for identifier, entry in existing.items()
            ):
                continue
            report_progress(f"Refreshing folder: {folder}")
            first_result = len(results)
            try:
                paths = sorted(path for path in Path(folder).iterdir() if path.is_file())
            except OSError as error:
                LOGGER.warning("Could not read configured document folder: %s", type(error).__name__)
                failed_folders.append(folder)
                results.append({"folder": folder, "status": "failed", "error": "Folder cannot be read."})
                continue
            seen = set()
            for path in paths:
                if path.name == ".DS_Store" or path.name.startswith("._"):
                    continue
                check_cancelled()
                report_progress(f"Importing {path.name}")
                identifier = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()
                if selected is not None and identifier not in selected:
                    continue
                seen.add(identifier)
                try:
                    identifier = self.library.ingest(path)
                    with closing(self.library.connect()) as connection:
                        current = connection.execute(
                            "SELECT current_version FROM documents WHERE id=?",
                            (identifier,),
                        ).fetchone()
                    previous = existing.get(identifier, {}).get("current_version")
                    status = ("new" if previous is None else
                              "unchanged" if current["current_version"] == previous else "updated")
                    results.append({"filename": path.name, "document_id": identifier, "status": status})
                except ExtractionError as error:
                    failed_documents.append(identifier)
                    results.append({"filename": path.name, "document_id": identifier,
                                    "status": "failed", "error": str(error)})
            for identifier, entry in existing.items():
                source = Path(entry["source_path"])
                if (str(source.parent) == folder and identifier not in seen
                        and (selected is None or identifier in selected)
                        and source.name != ".DS_Store" and not source.name.startswith("._")):
                    failed_documents.append(identifier)
                    results.append({"filename": source.name, "document_id": identifier,
                                    "status": "failed", "error": "Source file is missing."})
            if len(results) == first_result:
                results.append({"folder": folder, "status": "empty"})
        return {"results": results, "failed_documents": failed_documents, "failed_folders": failed_folders}

    def processing_status(self, documents: list[dict]) -> dict[str, dict]:
        with closing(self.library.connect()) as connection:
            tables = {row["name"] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )}
            indexed = set()
            notes: dict[int, list[str]] = {}
            if "search_versions" in tables:
                indexed = {row["version_id"] for row in connection.execute("SELECT version_id FROM search_versions")}
            if "prepared_notes" in tables:
                for row in connection.execute("SELECT version_id, profile FROM prepared_notes"):
                    try:
                        generator = json.loads(row["profile"])["generator"]
                    except (ValueError, KeyError, TypeError):
                        LOGGER.warning("Invalid stored prepared-note profile for version %s", row["version_id"])
                        continue
                    if isinstance(generator, str):
                        notes.setdefault(row["version_id"], []).append(generator)
        return {
            entry["id"]: {
                "index_saved": entry["current_version"] in indexed,
                "note_models": notes.get(entry["current_version"], []),
            }
            for entry in documents
        }

    def _create_session(self, document_ids: list[str], model: str) -> QuerySession:
        search = DocumentSearch(
            self.library, get_embeddings(EMBEDDING_MODEL), EMBEDDING_MODEL,
        )
        return QuerySession(
            search, get_planner(REWRITE_MODEL), get_llm(model), document_ids,
            enumeration_model=get_llm(REWRITE_MODEL),
        )

    def options(self) -> dict:
        documents = []
        entries = self.library.list_documents()
        processing = self.processing_status(entries)
        for entry in entries:
            quality = entry["quality"]
            documents.append({
                "id": entry["id"],
                "filename": Path(entry["source_path"]).name,
                "extraction_status": quality["status"] if quality else "unavailable",
                "available": entry["current_version"] is not None,
                "quality": quality,
                "latest_attempt_status": entry["latest_attempt_status"],
                "latest_attempt_reason": entry["latest_attempt_reason"],
                "processing": processing[entry["id"]],
            })
        return {
            "documents": documents, "models": list(MODELS), "model_descriptions": MODEL_DESCRIPTIONS,
            "medical_model": MEDICAL_MODEL, "medical_notice": MEDICAL_NOTICE, "folders": self.folders(),
        }

    def process_all(self, documents: list[dict], model: str, max_seconds: int, *,
                    log_prompts: bool, refresh: dict | None = None) -> dict:
        refresh = refresh or {"results": [], "failed_documents": [], "failed_folders": []}
        available = [entry for entry in documents if entry["current_version"] is not None]
        session = self.session_factory([entry["id"] for entry in available], model) if available else None
        results = []
        failures = 0
        for position, entry in enumerate(documents, 1):
            check_cancelled()
            item = {
                "document_id": entry["id"], "filename": Path(entry["source_path"]).name,
                "version_id": entry["current_version"], "index": "skipped", "notes": "skipped",
                "extraction_quality": entry["quality"], "latest_attempt_status": entry["latest_attempt_status"],
            }
            if entry["current_version"] is None:
                item["error"] = "No successfully extracted version is available."
                results.append(item)
                continue
            if (entry["id"] in refresh["failed_documents"]
                    or str(Path(entry["source_path"]).parent) in refresh["failed_folders"]):
                item["error"] = "Source refresh failed; the previous version was not processed."
                failures += 1
                results.append(item)
                continue
            assert session is not None
            callback = progress_callback.get()
            token = None
            if callback is not None:
                def update_progress(message: str, report: Callable[[str], None] = callback) -> None:
                    report(f"Document {position}/{len(documents)}: {message}")
                token = progress_callback.set(update_progress)
            stage = "index"
            try:
                report_progress("checking search index")
                indexed = session.search.index([entry["id"]])
                item["index"] = "indexed" if indexed["indexed_versions"] else "reused"
                check_cancelled()
                stage = "notes"
                report_progress("checking prepared notes")
                prepared = prepare_notes(self.library, session.search, session.model, [entry["id"]],
                                         max_seconds=max_seconds, log_prompts=log_prompts)
                item["notes"] = "reused" if prepared["documents"][0]["reused"] else "prepared"
                current = self.library.snapshots([entry["id"]])[0]
                if (current.version_id != entry["current_version"]
                        or prepared["documents"][0]["version_id"] != entry["current_version"]):
                    stage = "index"
                    raise DocumentQueryError("Document version changed during processing. Rerun the batch.")
            except DocumentQueryError as error:
                item[stage] = "failed"
                item["error"] = str(error)
                failures += 1
                LOGGER.warning("Bulk document processing failed stage=%s document=%s: %s",
                               stage, entry["id"], error)
            except (httpx.HTTPError, ConnectionError, ResponseError) as error:
                item[stage] = "failed"
                item["error"] = "Local model request failed. Check Ollama and the selected model."
                failures += 1
                LOGGER.warning("Bulk document processing failed stage=%s document=%s: %s",
                               stage, entry["id"], error)
            except (OSError, sqlite3.Error) as error:
                item[stage] = "failed"
                item["error"] = "Local storage or system error. Check application logs."
                failures += 1
                LOGGER.warning("Bulk document processing failed stage=%s document=%s: %s",
                               stage, entry["id"], error)
            finally:
                if token is not None:
                    progress_callback.reset(token)
            results.append(item)
        warnings = ["Prepared notes are experimental retrieval aids, not complete or verified facts."]
        if not documents:
            warnings.append("No documents are in the catalogue. Import documents first.")
        return {
            "formatted": json.dumps({"refresh": refresh["results"], "documents": results},
                                    ensure_ascii=False, indent=2),
            "evidence": [],
            "coverage": {"failed_documents": failures, "failed_refreshes": sum(
                item["status"] == "failed" for item in refresh["results"]),
                "unavailable_documents": len(documents) - len(available),
                         "exhaustive": False},
            "warnings": warnings,
        }

    def execute(self, payload: object) -> dict:
        required_fields = {"document_ids", "action", "model", "presentation", "question"}
        if (not isinstance(payload, dict)
                or not required_fields <= payload.keys()
                or payload.keys() - required_fields - {
                    "log_prompts", "pages", "max_seconds", "fresh", "use_prepared_notes", "folder", "file",
                }):
            raise DocumentQueryError("Request must contain document_ids, action, model, presentation, and question.")
        document_ids = payload["document_ids"]
        action = payload["action"]
        model = payload["model"]
        presentation = payload["presentation"]
        question = payload["question"]
        log_prompts = payload.get("log_prompts", False)
        max_seconds = payload.get("max_seconds")
        fresh = payload.get("fresh", False)
        use_prepared = payload.get("use_prepared_notes", False)
        if action == "choose_folder":
            if document_ids or "folder" in payload or "file" in payload:
                raise DocumentQueryError("Invalid folder selection request.")
            report_progress("Choose or cancel in the macOS folder dialog.")
            folder = choose_local_folder()
            return {"folder": folder, "formatted": "", "evidence": [], "warnings": [], "coverage": {}}
        if action == "import_file":
            file = payload.get("file")
            if (document_ids or "folder" in payload or not isinstance(file, str)
                    or not file.strip() or len(file) > 4096):
                raise DocumentQueryError("Enter an absolute local file path.")
            path = Path(file.strip()).expanduser()
            if not path.is_absolute():
                raise DocumentQueryError("Enter an absolute local file path.")
            try:
                self.library.ingest(path)
            except ExtractionError as error:
                raise DocumentQueryError(f"Import failed: {error}") from error
            return {"formatted": "", "evidence": [], "warnings": [], "coverage": {}}
        if action in ("add_folder", "remove_folder", "refresh_folders"):
            if document_ids or "file" in payload or (action == "refresh_folders" and "folder" in payload):
                raise DocumentQueryError("Invalid folder request.")
            if action != "refresh_folders":
                self.update_folder(action, payload.get("folder"))
                refresh = {"results": [], "failed_documents": [], "failed_folders": []}
            else:
                refresh = self.refresh_folders()
            return {"formatted": json.dumps(refresh["results"], ensure_ascii=False, indent=2),
                    "evidence": [], "warnings": [], "coverage": {
                        "failed_refreshes": sum(item["status"] == "failed" for item in refresh["results"]),
                    }}
        if "folder" in payload or "file" in payload:
            raise DocumentQueryError("Paths are only supported for import and folder management.")
        if "use_prepared_notes" in payload and (action != "ask" or type(use_prepared) is not bool):
            raise DocumentQueryError("Prepared notes can only be selected for focused questions.")
        if (use_prepared or action in ("prepare", "process_all", "process_selected")) and model == MEDICAL_MODEL:
            raise DocumentQueryError("Prepared notes are not supported for the medical model.")
        if "fresh" in payload and (action not in ("summarize", "compare") or type(fresh) is not bool):
            raise DocumentQueryError("Start from scratch must be true or false for summaries or comparisons.")
        if max_seconds is not None and (
            action not in ("summarize", "compare", "prepare", "process_all", "process_selected") or type(max_seconds) is not int
            or not 30 <= max_seconds <= 7200
        ):
            raise DocumentQueryError("Synthesis or preparation time budget must be 30 to 7200 seconds.")
        if "max_seconds" in payload and max_seconds is None:
            raise DocumentQueryError("Synthesis time budget must be 30 to 7200 seconds for summaries or comparisons.")
        if type(log_prompts) is not bool:
            raise DocumentQueryError("log_prompts must be true or false.")
        if (not isinstance(document_ids, list) or (not document_ids and action != "process_all")
                or len(document_ids) > 100
                or any(not isinstance(identifier, str) for identifier in document_ids)
                or len(set(document_ids)) != len(document_ids)):
            raise DocumentQueryError("Select one or more distinct documents.")
        if action == "process_all" and document_ids:
            raise DocumentQueryError("Bulk processing uses all catalogue documents, not a selection.")
        if action not in ACTIONS:
            raise DocumentQueryError("Choose a supported action.")
        if model not in MODELS:
            raise DocumentQueryError("Choose an available answer model.")
        if presentation not in FORMATS:
            raise DocumentQueryError("Choose a supported answer format.")
        if (not isinstance(question, str) or len(question) > 2000
                or (action not in ("index", "prepare", "process_all", "process_selected") and not question.strip())):
            raise DocumentQueryError("Enter a question or request of at most 2000 characters.")
        if action == "compare" and len(document_ids) < 2:
            raise DocumentQueryError("Choose at least two documents to compare.")

        catalogue = self.library.list_documents()
        if action == "process_all":
            if "pages" in payload:
                raise DocumentQueryError("Page selection is only supported for visual review.")
            refresh = self.refresh_folders()
            catalogue = self.library.list_documents()
            return self.process_all(catalogue, model, max_seconds if max_seconds is not None else 600,
                                    log_prompts=log_prompts, refresh=refresh)
        available = {item["id"]: item for item in catalogue if item["current_version"] is not None}
        if any(identifier not in available for identifier in document_ids):
            raise DocumentQueryError("A selected document is unavailable. Reload the page and select again.")
        if action == "process_selected":
            if "pages" in payload:
                raise DocumentQueryError("Page selection is only supported for visual review.")
            refresh = self.refresh_folders(set(document_ids))
            available = {item["id"]: item for item in self.library.list_documents()
                         if item["current_version"] is not None}
            refresh["failed_documents"].extend(
                identifier for identifier in document_ids
                if available[identifier]["latest_attempt_status"] == "failed"
            )
            return self.process_all([available[identifier] for identifier in document_ids], model,
                                    max_seconds if max_seconds is not None else 600,
                                    log_prompts=log_prompts, refresh=refresh)

        if action == "visual_review":
            if len(document_ids) != 1:
                raise DocumentQueryError("Select exactly one document for visual review.")
            if presentation != "prose" or log_prompts:
                raise DocumentQueryError("Visual review uses prose and no prompt logging.")
            pages = payload.get("pages")
            if not isinstance(pages, list) or any(type(page) is not int for page in pages):
                raise DocumentQueryError("Select positive page numbers for visual review.")
            return visual_review(self.library, document_ids[0], question, pages)
        if "pages" in payload:
            raise DocumentQueryError("Page selection is only supported for visual review.")

        key = (tuple(document_ids), model)
        session = self._session
        new_session = False
        if session is None or key != self._session_key:
            session = self.session_factory(document_ids, model)
            self._session = session
            self._session_key = key
            new_session = True

        if action != "ask" and not new_session:
            session.select(document_ids)

        if action == "index":
            indexed = session.search.index(document_ids)
            return {
                "formatted": json.dumps(indexed, ensure_ascii=False, indent=2),
                "evidence": [],
                "coverage": {},
                "warnings": [],
            }
        if action == "prepare":
            if max_seconds is None:
                prepared = prepare_notes(self.library, session.search, session.model, document_ids,
                                         log_prompts=log_prompts)
            else:
                prepared = prepare_notes(self.library, session.search, session.model, document_ids,
                                         max_seconds=max_seconds, log_prompts=log_prompts)
            return {
                "formatted": json.dumps(prepared, ensure_ascii=False, indent=2),
                "evidence": [], "coverage": {"exhaustive": False},
                "warnings": ["Prepared notes are experimental retrieval aids, not complete or verified facts."],
            }

        if action == "search":
            found = session.search.search(question, document_ids)
            result = AnswerResult(
                "Retrieved passages (search output, not a generated answer).",
                [dict(record, label=index)
                 for index, record in enumerate(found["passages"], 1)],
                found["coverage"],
            )
        elif action in ("summarize", "compare"):
            if max_seconds is None:
                result = synthesize(self.library, session.model, action, question, document_ids,
                                    log_prompts=log_prompts, resume=not fresh)
            else:
                result = synthesize(self.library, session.model, action, question, document_ids,
                                    log_prompts=log_prompts, max_seconds=max_seconds, resume=not fresh)
        else:
            if use_prepared:
                formatted = session.execute(
                    question, presentation, log_prompts=log_prompts, use_prepared_notes=True,
                )
            else:
                formatted = session.execute(question, presentation, log_prompts=log_prompts)
            result = session.previous_result
            if result is None:
                return {
                    "formatted": formatted, "evidence": [], "coverage": {},
                    "warnings": [],
                }

        warnings = (["This answer uses prepared notes and is non-exhaustive. Verify the cited sources."]
                    if use_prepared else [])
        for document in result.coverage.get("documents", []):
            quality = document.get("quality") or {}
            if quality.get("status") not in ("complete", "extracted") or quality.get("issues"):
                warnings.append(
                    f"Document version {document['version_id']} extraction requires review."
                )
            if document.get("latest_attempt_status") == "failed":
                warnings.append(
                    f"Document version {document['version_id']} has a failed latest extraction attempt."
                )
        warned_sources = set()
        for record in result.evidence:
            quality = record.get("quality") or {}
            if (quality.get("status") not in ("complete", "extracted") or quality.get("issues")):
                source = record.get("source", "A cited source")
                if source not in warned_sources:
                    warnings.append(
                        f"{source} has extraction quality flags; verify its cited content against the original."
                    )
                    warned_sources.add(source)
        evidence_sources = []
        from document_search import source_label
        for record in result.evidence:
            evidence_sources.append(source_label(record))
        return {
            "formatted": render_answer(result, presentation),
            "evidence": evidence_sources,
            "coverage": result.coverage,
            "warnings": warnings,
        }


class LocalHTTPServer(ThreadingHTTPServer):
    """HTTP server that is always bound only to the IPv4 loopback interface."""

    allow_reuse_address = True
    request_queue_size = 5

    def __init__(self, port: int, app: DocumentWebApp) -> None:
        self.app = app
        self.query_lock = Lock()
        self.request_lock = Lock()
        self.active_request: tuple[str, Event] | None = None
        self.active_progress = "Starting request..."
        super().__init__(("127.0.0.1", port), RequestHandler)


class RequestHandler(BaseHTTPRequestHandler):
    server: LocalHTTPServer
    protocol_version = "HTTP/1.1"
    server_version = "ArchiveItLocal/1"
    sys_version = ""
    timeout = 30

    def handle(self) -> None:
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
            LOGGER.info("Browser disconnected before the response completed")

    def log_message(self, format_string: str, *args: object) -> None:
        LOGGER.debug("Browser request handled status=%s", args[1] if len(args) > 1 else "unknown")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.close_connection = True
        self.send_response(status)
        self.send_header("Connection", "close")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
            "connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, value: dict) -> None:
        body = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _origin_is_local(self) -> bool:
        expected_host = f"127.0.0.1:{self.server.server_port}"
        origin = self.headers.get("Origin")
        try:
            parsed = urlsplit(origin) if origin else None
        except ValueError:
            return False
        return (
            self.headers.get("Host") == expected_host
            and parsed is not None
            and parsed.scheme == "http"
            and parsed.netloc == expected_host
            and parsed.path == ""
            and not parsed.query
            and not parsed.fragment
        )

    def do_GET(self) -> None:
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            self._send_json(403, {"error": "Use the local browser address printed by the server."})
            return
        parsed = urlsplit(self.path)
        if self.path == "/":
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/options":
            self._send_json(200, self.server.app.options())
        elif parsed.path == "/api/progress":
            try:
                params = parse_qs(parsed.query, keep_blank_values=True, max_num_fields=1)
                if set(params) != {"request_id"} or len(params["request_id"]) != 1:
                    raise ValueError("Invalid request")
                with self.server.request_lock:
                    active = self.server.active_request
                    if active is None or active[0] != params["request_id"][0]:
                        self._send_json(404, {"error": "Request is not active."})
                        return
                    progress = self.server.active_progress
                self._send_json(200, {"progress": progress})
            except ValueError:
                self._send_json(400, {"error": "Invalid progress request."})
        elif parsed.path == "/api/visual-pages":
            try:
                params = parse_qs(parsed.query, keep_blank_values=True, max_num_fields=1)
                if set(params) != {"document_id"} or len(params["document_id"]) != 1 or not params["document_id"][0]:
                    raise DocumentQueryError("Select exactly one document for visual review.")
                _, suffix, data = stored_original(self.server.app.library, params["document_id"][0])
                self._send_json(200, {"page_count": page_count(data, suffix),
                                      "max_pages": MAX_VISION_PAGES})
            except DocumentQueryError as error:
                self._send_json(400, {"error": str(error)})
            except ValueError:
                self._send_json(400, {"error": "Select exactly one document for visual review."})
        elif parsed.path == "/api/visual-preview":
            try:
                params = parse_qs(parsed.query, keep_blank_values=True, max_num_fields=3)
                if (set(params) != {"document_id", "version", "page"}
                        or any(len(values) != 1 for values in params.values())
                        or not params["document_id"][0]
                        or any(not params[key][0].isascii() or not params[key][0].isdecimal()
                               for key in ("version", "page"))):
                    raise DocumentQueryError("Invalid visual preview request.")
                version, suffix, data = stored_original(self.server.app.library, params["document_id"][0])
                if version != int(params["version"][0]):
                    raise DocumentQueryError("Document version changed; repeat visual review.")
                image = render_pages(data, suffix, [int(params["page"][0])])[0]
                self._send(200, image, "image/png")
            except DocumentQueryError as error:
                self._send_json(400, {"error": str(error)})
            except ValueError:
                self._send_json(400, {"error": "Invalid visual preview request."})
        else:
            self._send_json(404, {"error": "Not found."})

    def do_POST(self) -> None:
        if self.path not in ("/api/query", "/api/cancel"):
            self.close_connection = True
            self._send_json(404, {"error": "Not found."})
            return
        if not self._origin_is_local() or self.headers.get("X-Archive-It-Request") != "1":
            self.close_connection = True
            self._send_json(403, {"error": "Request origin is not allowed."})
            return
        if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
            self.close_connection = True
            self._send_json(415, {"error": "Requests must use application/json."})
            return
        content_length = self.headers.get("Content-Length", "")
        if not content_length.isascii() or not content_length.isdecimal():
            self.close_connection = True
            self._send_json(411, {"error": "A valid request size is required."})
            return
        if len(content_length) > 10:
            self.close_connection = True
            self._send_json(413, {"error": "Request exceeds the size limit."})
            return
        size = int(content_length)
        if size > MAX_REQUEST_BYTES:
            self.close_connection = True
            self._send_json(413, {"error": "Request exceeds the size limit."})
            return
        try:
            payload = json.loads(self.rfile.read(size))
            if self.path == "/api/cancel":
                if (not isinstance(payload, dict) or set(payload) != {"request_id"}
                        or not isinstance(payload["request_id"], str)):
                    raise DocumentQueryError("Invalid cancellation request.")
                with self.server.request_lock:
                    active = self.server.active_request
                    if active is None or active[0] != payload["request_id"]:
                        self._send_json(409, {"error": "The request is no longer active or has not started."})
                        return
                    active[1].set()
                self._send_json(200, {"status": "cancellation_requested"})
                return
            request_id = self.headers.get("X-Archive-It-Request-Id")
            if request_id is not None:
                try:
                    if str(UUID(request_id, version=4)) != request_id:
                        raise ValueError("Invalid request ID")
                except ValueError as error:
                    raise DocumentQueryError("Invalid request identifier.") from error
            else:
                request_id = str(uuid4())
            if not self.server.query_lock.acquire(blocking=False):
                LOGGER.info("Browser query rejected while another query is active")
                self._send_json(409, {
                    "error": "Another query is running. Wait for it to finish, then retry.",
                })
                return
            cancellation = Event()
            with self.server.request_lock:
                self.server.active_request = (request_id, cancellation)
                self.server.active_progress = "Starting request..."
            token = request_cancellation.set(cancellation)
            def update_progress(message: str) -> None:
                with self.server.request_lock:
                    self.server.active_progress = message
            progress_token = progress_callback.set(update_progress)
            try:
                check_cancelled()
                result = self.server.app.execute(payload)
            finally:
                progress_callback.reset(progress_token)
                request_cancellation.reset(token)
                with self.server.request_lock:
                    cancelled = cancellation.is_set()
                    self.server.active_request = None
                if cancelled:
                    self.server.app._session = None
                    self.server.app._session_key = None
                self.server.query_lock.release()
            if cancelled:
                raise RequestCancelled("Request cancelled.")
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json(400, {"error": "Request must contain valid JSON."})
            return
        except RequestCancelled:
            self._send_json(409, {"error": "Request cancelled. Conversation reset.", "cancelled": True})
            return
        except DocumentQueryError as error:
            self._send_json(400, {"error": str(error)})
            return
        except (httpx.HTTPError, ConnectionError, ResponseError):
            LOGGER.warning("Local browser query failed during local model request", exc_info=True)
            self._send_json(502, {
                "error": "Local model request failed. Check Ollama and the selected model.",
            })
            return
        except (OSError, ValueError, RuntimeError):
            LOGGER.exception("Local browser query failed")
            self._send_json(500, {"error": "The local query failed. Check application logs."})
            return
        self._send_json(200, result)


def serve(library: DocumentLibrary, port: int = 8765) -> None:
    if type(port) is not int or not 1 <= port <= 65535:
        raise DocumentQueryError("Port must be between 1 and 65535.")
    app = DocumentWebApp(library)
    try:
        server = LocalHTTPServer(port, app)
    except OSError as error:
        raise DocumentQueryError(
            f"Could not start the local browser UI on port {port}; choose another port."
        ) from error
    with server:
        address = f"http://127.0.0.1:{server.server_port}/"
        print(f"Archive It browser UI: {address}", flush=True)
        LOGGER.info("Local browser UI started")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nBrowser UI stopped.", flush=True)
        finally:
            server.server_close()
