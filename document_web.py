"""Local browser UI for searching and asking questions about personal documents."""

import hashlib
import json
import sqlite3
import subprocess
import sys
from collections import deque
from collections.abc import Callable
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock
from time import monotonic
from urllib.parse import parse_qs, urlsplit
from uuid import UUID, uuid4

import httpx
from ollama import Client, ResponseError

from app_logging import LOGGER
from chatbot_tech_doc import (
    CHAT_MODEL, EMBEDDING_MODEL, OLLAMA_BASE_URL, REWRITE_MODEL, get_embeddings, get_llm,
)
from document_cancellation import RequestCancelled, check_cancelled, request_cancellation
from document_library import DocumentLibrary, DocumentQueryError, ExtractionError, IMAGE_FORMATS
from document_processing import DocumentsNotReady, ProcessingStore
from document_progress import progress_callback, report_progress
from document_prepared import prepare_notes
from document_query import QuerySession, get_planner, render_answer
from document_search import AnswerResult, DocumentSearch, index_profile
from document_synthesis import synthesize
from document_vision import MAX_VISION_PAGES, page_count, render_pages, stored_original, visual_review
from document_vision_benchmark import CANDIDATES, qualify
from medical_model import MEDICAL_MODEL, MEDICAL_NOTICE

MAX_REQUEST_BYTES = 32768
MODELS = (CHAT_MODEL, REWRITE_MODEL, MEDICAL_MODEL)
MODEL_DESCRIPTIONS = {
    CHAT_MODEL: "Default for general document questions, summaries, and comparisons.",
    REWRITE_MODEL: "Smaller general-purpose option for document questions and structured extraction.",
    MEDICAL_MODEL: "Experimental lab-report extraction and explanation; not diagnosis or treatment. Requires clinician review.",
}
ACTIONS = ("ask", "search", "summarize", "compare", "index", "prepare", "process_all", "process_selected", "qualify_vision",
           "visual_review", "add_folder", "remove_folder", "refresh_folders", "import_file", "choose_folder",
           "save_model_settings", "choose_files")
FORMATS = ("prose", "list", "ascii_table", "csv")
FOLDER_DIALOG_SCRIPT = """
tell application "Finder" to activate
try
    return POSIX path of (choose folder with prompt "Choose a document folder")
on error number -128
    return ""
end try
"""
FILE_DIALOG_SCRIPT = """
tell application "Finder" to activate
try
    set selectedFiles to choose file with prompt "Choose documents to add" with multiple selections allowed
    set selectedPaths to {}
    repeat with selectedFile in selectedFiles
        set end of selectedPaths to POSIX path of selectedFile
    end repeat
    set AppleScript's text item delimiters to ASCII character 0
    return selectedPaths as text
on error number -128
    return ""
end try
"""


def _choose_local(script: str, kind: str) -> str | None:
    if sys.platform != "darwin":
        raise DocumentQueryError(f"The {kind} chooser is available on macOS only; enter a local {kind} path.")
    try:
        result = subprocess.run(
            ["/usr/bin/osascript", "-e", script],
            capture_output=True, text=True, timeout=600, check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise DocumentQueryError(f"{kind.capitalize()} selection timed out. Try again.") from error
    except OSError as error:
        LOGGER.warning("Could not start the macOS %s chooser: %s", kind, type(error).__name__)
        raise DocumentQueryError(f"Could not open the macOS {kind} chooser. Check application logs.") from error
    if result.returncode:
        LOGGER.warning("macOS %s chooser failed with status %d", kind, result.returncode)
        raise DocumentQueryError(
            f"The macOS {kind} chooser failed. Check macOS Automation permissions and application logs."
        )
    return result.stdout.removesuffix("\n") or None


def choose_local_folder() -> str | None:
    return _choose_local(FOLDER_DIALOG_SCRIPT, "folder")


def choose_local_files() -> list[str] | None:
    selected = _choose_local(FILE_DIALOG_SCRIPT, "file")
    return selected.split("\0") if selected is not None else None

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
.app { display: grid; grid-template-columns: 230px minmax(0, 1fr); min-height: 100vh; }
.sidebar { position: sticky; top: 0; height: 100vh; padding: 28px 16px; background: #20372b; color: #e8eee8; display: flex; flex-direction: column; }
.brand { padding: 0 12px 24px; font-size: 19px; font-weight: 750; letter-spacing: -.03em; }
.brand small { display: block; color: #a7baac; font-size: 11px; font-weight: 500; letter-spacing: .03em; }
.nav-heading { margin: 20px 12px 8px; color: #a5b8a9; font-size: 11px; font-weight: 750; letter-spacing: .1em; text-transform: uppercase; }
.nav-item { display: block; width: 100%; padding: 10px 12px; border: 0; border-radius: 7px; color: #c5d3c8; background: transparent; text-align: left; }
.nav-item:hover { background: #30483b; }
.nav-item[aria-current="page"] { color: white; background: #395648; font-weight: 650; }
.nav-icon { display: inline-block; width: 28px; color: #b7cdb5; }
.nav-item.secondary { padding-left: 23px; font-size: 12px; color: #b1c8b6; }
.sidebar-bottom { margin-top: auto; border-top: 1px solid #49614f; padding-top: 16px; }
.privacy { padding: 12px; color: #abc1af; font-size: 11px; }
.mobile-bar { display: none; }
main, form, section { min-width: 0; }
.topbar { display: flex; justify-content: space-between; align-items: center; gap: 1rem; min-height: 66px; padding: 0 3rem; border-bottom: 1px solid #e1e6de; background: #fbfcf9; }
.crumb { color: #718077; font-size: 13px; }
.local-badge { color: #52775b; font-size: 12px; font-weight: 650; }
.content { max-width: 1170px; margin: auto; padding: 36px 40px 70px; }
h1 { margin: .15rem 0 .6rem; font-size: clamp(28px, 3.5vw, 39px); line-height: 1.2; letter-spacing: -.04em; }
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
.activity-body { flex: 1; min-width: 0; }
.activity-heading { display: flex; flex-wrap: wrap; align-items: center; gap: .6rem; font-size: 13px; }
.activity-elapsed { color: #405b48; font-size: 13px; font-weight: 650; }
.activity-spinner { flex: 0 0 18px; width: 18px; height: 18px; border: 2px solid #c5d8c6; border-top-color: #315d46; border-radius: 50%; animation: spin 1s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }
@media (prefers-reduced-motion: reduce) { .activity-spinner { animation: none; } }
#status { min-height: 1.5rem; margin: 0; font-size: 13px; }
.activity-steps { margin: .4rem 0 0; padding: 0; list-style: none; color: #627568; font-size: 12px; }
.activity-steps li { display: flex; gap: .5rem; margin-top: .2rem; }
.activity-steps li::before { content: "•"; color: #729576; }
.activity-steps li:last-child { color: #304c38; font-weight: 650; }
.activity:has(#status:empty):has(.activity-spinner[hidden]) { display: none; }
.activity:has(.activity-spinner[hidden]) { position: static; background: transparent; border: 0; padding: 0; }
.activity:has(.activity-spinner[hidden]) #cancel { display: none; }
.activity details { margin: .4rem 0 0; font-size: 12px; }
#result { white-space: pre-wrap; overflow-wrap: anywhere; }
#result:empty { display: none; }
#result pre { white-space: pre-wrap; overflow-wrap: anywhere; max-width: 100%; }
#result pre { font: inherit; }
.page-preview { max-width: 100%; height: auto; }
.preview-trigger { display: block; padding: 0; border: 0; background: transparent; }
.preview-trigger:hover { outline: 2px solid #7fa998; }
.preview-dialog { width: min(850px, calc(100vw - 2rem)); height: min(750px, calc(100vh - 2rem)); min-width: min(320px, calc(100vw - 2rem)); min-height: min(320px, calc(100vh - 2rem)); max-width: calc(100vw - 2rem); max-height: calc(100vh - 2rem); padding: 1rem; border: 1px solid #aebfb0; border-radius: 11px; resize: both; overflow: auto; }
.preview-dialog[open] { display: flex; flex-direction: column; }
.preview-dialog::backdrop { background: #10251c99; }
.preview-dialog-header { display: flex; justify-content: space-between; align-items: center; gap: .75rem; }
.preview-dialog .buttons { align-items: center; margin-bottom: .5rem; gap: .4rem; }
.preview-dialog .page-picker { display: flex; align-items: center; gap: .4rem; margin: 0; }
.preview-dialog .page-picker input { width: 5rem; padding: .5rem; }
.preview-viewport { flex: 1; min-height: 3rem; overflow: auto; border: 1px solid #d5dfd4; background: #edf0ec; cursor: grab; touch-action: none; }
.preview-viewport:active { cursor: grabbing; }
.preview-viewport:focus-visible { outline: 3px solid #7fa998; outline-offset: 2px; }
.preview-viewport img { display: block; max-width: none; height: auto; margin: 0 auto; user-select: none; }
.turn { margin: 0; }
.source { border-left: 3px solid #a8c3a6; margin: .75rem 0; padding-left: .75rem; }
.warning { color: #895000; }
details { margin: 1rem 0; }
summary { cursor: pointer; color: #526b59; font-weight: 650; }
#processing-status { padding: 0; list-style: none; }
#processing-status li { padding: .8rem 0; border-top: 1px solid #edf0ec; }
.archive-summary { border-left: 4px solid #527d5e; }
.archive-summary-header { display: flex; justify-content: space-between; flex-wrap: wrap; gap: .75rem; }
.archive-summary-header > div:first-child { flex: 1 1 250px; min-width: 0; }
.archive-summary-header .buttons { align-items: flex-start; margin-bottom: 0; }
.archive-summary-header p { margin: .3rem 0; font-size: 14px; }
.archive-summary .note { margin: .4rem 0; }
.archive-counts { display: grid; grid-template-columns: repeat(auto-fit, minmax(100px, 1fr)); gap: .65rem; margin: .75rem 0; }
.archive-count { padding: .5rem; border: 1px solid #e0e6dd; border-radius: 8px; }
.archive-count strong { display: block; margin-bottom: .4rem; font-size: 22px; }
.archive-count .status-badge { padding: 0; background: transparent; }
.status-badge { display: inline-flex; align-items: center; gap: .4rem; padding: .2rem .55rem; border-radius: 5px; font-size: 12px; font-weight: 650; }
.status-ready { color: #235038; background: #e7f3ea; }
.status-warning { color: #784700; background: #fff1d6; }
.status-processing { color: #204e80; background: #e6effb; }
.status-waiting { color: #4d5964; background: #edf0f3; }
.status-failed { color: #922e2e; background: #fbe9e9; }
.status-icon { display: inline-block; flex: 0 0 auto; font-size: 16px; line-height: 1; }
.status-processing .status-icon { animation: spin 1.5s linear infinite; }
.document-metadata { display: block; margin-top: .35rem; }
@media (prefers-reduced-motion: reduce) { .status-processing .status-icon { animation: none; } }
.document-choice { display: grid; grid-template-columns: 20px 36px minmax(0, 1fr) auto; align-items: center; gap: 13px; margin: 0; padding: 18px 0; border-top: 1px solid #edf0ec; }
.document-choice input { margin-top: .2rem; accent-color: #315d46; }
.document-choice > span { display: grid; gap: .35rem; min-width: 0; overflow-wrap: anywhere; }
.document-choice input:disabled + span { opacity: .6; }
.hero { padding: 30px; background: linear-gradient(110deg, #edf3e7, #fcfdf9); }
.hero p { max-width: 650px; }
.journey { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin: 22px 0 28px; }
.journey-item { text-align: left; padding: 19px; border: 1px solid #dfe6dc; border-radius: 10px; background: white; color: #344c3b; }
.journey-item:hover { border-color: #87aa87; background: #fbfdf8; }
.journey-item strong { display: block; font-size: 15px; margin: 12px 0 5px; }
.journey-item .note { display: block; }
.journey-icon, .file-mark { display: inline-grid; place-items: center; padding: 9px; background: #edf3e8; border-radius: 8px; color: #53784b; }
.file-mark { width: 34px; height: 41px; padding: 0; border: 1px solid #dce5d5; border-radius: 5px; }
.page-head, .library-toolbar, .selection-line, .question-footer { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
.page-head { align-items: flex-start; margin-bottom: 25px; }
.library-toolbar label { flex: 1 1 180px; margin-bottom: 0; }
.selection-line { margin: 16px 0; font-size: 13px; color: #65766a; }
.document-name { display: block; text-align: left; margin-bottom: .4rem; color: #344936; }
.examples, .mode-tabs { display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 18px; }
.examples { margin: 20px 0 0; }
.example { text-align: left; background: white; border: 1px solid #dfe6dc; border-radius: 7px; padding: 8px 10px; font-size: 12px; color: #58705a; }
.mode-tabs [aria-pressed="true"] { background: #315d46; color: white; border-color: #315d46; }
.scope-choice { display: flex; align-items: flex-start; gap: 12px; padding: 12px 0; border-top: 1px solid #edf0ec; }
.scope-choice > span { display: grid; gap: .4rem; }
.scope-dialog { width: min(650px, calc(100vw - 28px)); max-height: calc(100vh - 28px); padding: 24px; border: 1px solid #aebfb0; border-radius: 12px; }
.scope-dialog::backdrop { background: #10251c99; }
.empty-library { text-align: center; padding: 35px 15px; }
.source-button { margin-top: .5rem; }
.source-excerpt { white-space: pre-wrap; margin: .5rem 0; }
.preparation-report { margin-top: 15px; }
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
  .journey { grid-template-columns: 1fr; gap: 10px; }
  .journey-item { padding: 16px; }
  .hero { padding: 22px; }
  .document-choice { grid-template-columns: 20px minmax(0, 1fr); gap: 10px; }
  .document-choice .file-mark { display: none; }
  .document-choice > button { grid-column: 2; justify-self: start; }
}
</style>
</head>
<body>
<div class="mobile-bar"><strong>Archive It</strong><button id="menu-button" type="button" aria-controls="sidebar" aria-expanded="false">Menu</button></div>
<div class="app">
<aside id="sidebar" class="sidebar">
  <div class="brand">◧ &nbsp; Archive It<small>Answers from your documents</small></div>
  <nav aria-label="Main navigation">
    <button class="nav-item" type="button" data-page="overview" aria-current="page"><span class="nav-icon" aria-hidden="true">⌂</span>Overview</button>
    <p class="nav-heading">Library</p>
    <button class="nav-item" type="button" data-page="documents"><span class="nav-icon" aria-hidden="true">▤</span>Documents</button>
    <button class="nav-item secondary" type="button" data-page="processing"><span class="nav-icon" aria-hidden="true">◷</span>Preparation &amp; activity</button>
    <p class="nav-heading">Ask</p>
    <button class="nav-item" type="button" data-page="ask"><span class="nav-icon" aria-hidden="true">◌</span>Ask documents</button>
    <button class="nav-item" type="button" data-page="synthesis"><span class="nav-icon" aria-hidden="true">▧</span>Summarize &amp; compare</button>
  </nav>
  <div class="sidebar-bottom">
    <button class="nav-item" type="button" data-page="settings"><span class="nav-icon" aria-hidden="true">⚙</span>Settings</button>
    <p class="privacy">Your files and AI stay on this computer.</p>
  </div>
</aside>
<main>
<div class="topbar"><span class="crumb" id="breadcrumb">Overview</span><span class="local-badge">Local document library</span></div>
<div class="content">
  <div class="activity" id="activity">
    <span id="activity-spinner" class="activity-spinner" aria-hidden="true" hidden></span>
    <div class="activity-body">
      <div class="activity-heading"><strong id="activity-title" hidden>Working locally</strong><span id="activity-elapsed" class="activity-elapsed" hidden></span></div>
      <p id="status" role="status" aria-live="polite"></p>
      <details><summary>Activity details</summary><ol id="activity-steps" class="activity-steps" aria-label="Recent processing steps" hidden></ol></details>
    </div>
    <button class="button" id="cancel" type="button" disabled>Cancel request</button>
  </div>
  <section id="archive-summary" class="card archive-summary" hidden aria-labelledby="archive-summary-heading">
    <div class="archive-summary-header">
      <div><h2 id="archive-summary-heading">Archive readiness</h2><p id="archive-summary-message" role="status" aria-live="polite">Loading saved document status...</p></div>
      <div class="buttons"><button class="button" type="button" data-go="documents">Review documents</button><button class="button" type="button" data-go="processing">View activity</button></div>
    </div>
    <div id="archive-counts" class="archive-counts" aria-label="Document status counts"></div>
    <p id="archive-capabilities" class="note"></p>
    <p id="archive-completed" class="note"></p>
    <p class="note">Status is saved between visits. After changing a file, prepare it again. Check saved folders for newly added files.</p>
  </section>
  <form id="query-form" novalidate>
    <section data-view="overview" aria-labelledby="overview-heading">
      <div class="card hero"><p class="eyebrow">Your local document library</p><h1 id="overview-heading" tabindex="-1">Your documents. Clear answers.</h1>
        <p id="overview-intro" class="note">Find answers, understand details, and compare documents—with sources you can check.</p>
        <div class="buttons"><button class="button primary" type="button" id="overview-primary" data-go="import">Add documents</button><button class="button" type="button" data-go="documents">Review your library</button></div>
      </div>
      <div class="journey" aria-label="How Archive It works">
        <button class="journey-item" type="button" data-go="import"><span class="journey-icon" aria-hidden="true">▱</span><strong>Add documents</strong><span class="note">Choose files or a folder. No technical setup here.</span></button>
        <button class="journey-item" type="button" data-go="processing"><span class="journey-icon" aria-hidden="true">▤</span><strong>Prepare for questions</strong><span class="note">We read and organize them. Prepare again when files change.</span></button>
        <button class="journey-item" type="button" data-go="ask"><span class="journey-icon" aria-hidden="true">◌</span><strong>Ask &amp; verify</strong><span class="note">Ask in your own words. Open sources beside the answer.</span></button>
      </div>
      <div data-summary-slot="overview"></div>
      <div id="overview-attention" class="card" hidden><h2>A little preparation is needed</h2><p id="overview-attention-message" class="note"></p><button class="button" type="button" data-go="documents">Review documents</button></div>
    </section>
    <section data-view="documents" hidden aria-labelledby="documents-heading">
      <div class="page-head"><div><p class="eyebrow">Library</p><h1 id="documents-heading" tabindex="-1">Your documents</h1><p class="note page-intro">See what's ready, prepare new files, and choose what to ask about.</p></div>
        <div class="buttons"><button class="button" type="button" data-go="import">Add documents</button><button class="button primary" type="button" id="prepare-waiting">Review waiting files</button></div>
      </div>
      <div data-summary-slot="documents"></div>
      <div class="card">
        <div class="library-toolbar"><label for="document-search">Find a document<input id="document-search" type="search" placeholder="Search file names…"></label><label for="document-filter">Show<select id="document-filter"><option value="all">All documents</option><option value="ready">Ready to ask</option><option value="attention">Not ready / needs attention</option></select></label></div>
        <div class="selection-line"><span id="selection-count">0 selected</span><div class="buttons"><button class="link-button" id="select-all" type="button">Select all</button><button class="link-button" id="deselect-all" type="button">Deselect all</button></div></div>
        <select id="documents" name="document_ids" multiple hidden aria-label="Selected documents"></select>
        <div id="document-choices"></div>
        <p class="note">A question never starts preparation. Files that aren't ready are never silently excluded from your selection.</p>
        <div class="buttons"><button class="button primary" type="button" data-go="ask">Ask about selected documents</button><button class="button" type="button" data-go="processing">Prepare selected documents</button><button class="link-button" type="button" data-go="import">Manage saved folders</button></div>
      </div>
    </section>
    <section data-view="import" hidden aria-labelledby="folders-heading">
      <p class="eyebrow">Library</p><h1 id="folders-heading" tabindex="-1">Add your documents</h1>
      <p class="note page-intro">Choose files or a folder on this computer. Add now, prepare when you're ready, then ask questions.</p>
      <div class="card"><h2>Start with your files</h2><p class="note">PDFs, Word documents, text, and supported images. Adding them does not start reading or AI processing.</p>
        <div class="buttons"><button class="button primary" type="button" id="choose-files">Choose files</button><button class="button" id="browse-folder" type="button">Choose a folder</button></div>
        <p class="note">Files stay in their original locations. Folder discovery includes immediate files only, not subfolders.</p>
      </div>
      <div class="card"><h2>Saved folders</h2>
        <p class="note">Only immediate files are discovered; subfolders are not scanned. Discovery queues files without parsing them. Processing scans saved folders before preparing files. Removing a folder does not delete documents or files.</p>
        <label for="folders">Saved folders<select id="folders"></select></label>
        <div class="buttons"><button class="button" id="refresh-folders" type="button">Check folders for new or changed files</button><button class="button" id="remove-folder" type="button">Remove selected folder</button></div>
      </div>
      <details><summary>Last folder or file report</summary><div data-result-slot="import"></div></details>
      <details class="card"><summary>Advanced: enter a file or folder path</summary>
        <label for="folder-path">Local folder path<input id="folder-path" type="text" autocomplete="off" placeholder="/path/to/documents"></label>
        <button class="button" id="add-folder" type="button">Save folder</button>
        <label for="file-path">Absolute file path<input id="file-path" type="text" autocomplete="off" placeholder="/path/to/document.pdf"></label>
        <button class="button" id="import-file" type="button">Import file</button>
        <p class="note">Files are added without being read here. Open Preparation & activity to read and organize them for questions.</p>
      </details>
    </section>
    <section data-view="processing" hidden aria-labelledby="processing-heading">
      <p class="eyebrow">Library</p><h1 id="processing-heading" tabindex="-1">Preparation &amp; activity</h1>
      <p class="note page-intro">We read your files, make scanned pages searchable, and organize information for questions. Large libraries may take hours. You can leave and return later; completed work is saved.</p>
      <p class="note">Preparation uses your saved local AI defaults automatically. No model selection is needed here. <button class="link-button" type="button" data-go="settings">Review local AI setup</button></p>
      <div class="scope"><div><strong>Files to prepare</strong><span class="note scope-summary"></span></div><button class="link-button" type="button" data-choose-scope>Choose documents</button></div>
      <div class="workspace-grid"><div class="card" data-controls-slot="processing"></div>
      <aside class="card"><h2>Saved preparation status</h2>
        <p class="note">Readiness persists across restarts. Status reflects the last folder scan, not unscanned changes. Updates awaiting processing block queries rather than silently using an older version.</p>
        <ul id="processing-status"></ul><details class="preparation-report"><summary>Last preparation report</summary><div data-result-slot="processing"></div></details>
      </aside></div>
    </section>
    <section data-view="ask" hidden aria-labelledby="ask-heading">
      <p class="eyebrow">Ask &amp; verify</p><h1 id="ask-heading" tabindex="-1">What would you like to know?</h1>
      <p class="note page-intro">Ask in your own words. Your answer stays connected to the documents you choose.</p>
      <div class="scope"><div><strong>Your question will use</strong><span class="note scope-summary"></span></div><button class="link-button" type="button" data-choose-scope>Choose documents</button></div>
      <div class="workspace-grid"><div class="card" data-controls-slot="ask">
        <div class="mode-tabs"><button class="button" type="button" data-mode="ask">Ask a question</button><button class="button" type="button" data-mode="search">Find passages</button><button class="link-button" type="button" data-go="visual">Ask about page images</button></div>
        <div id="shared-controls">
          <label for="action" id="action-label">Action
              <select id="action" name="action" aria-describedby="action-description">
                <option value="ask" title="Answer a question using the selected documents.">Ask a question</option>
                <option value="search" title="Find relevant passages without generating an answer; requires indexing.">Search passages</option>
                <option value="summarize" title="Summarize the extracted text of the selected documents.">Summarize selected documents</option>
                <option value="compare" title="Compare extracted content across at least two selected documents.">Compare selected documents</option>
                <option value="process_selected" title="Extract, index, prepare page images, and publish selected documents for queries.">Process selected documents</option>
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
          <p id="medical-notice" class="warning" hidden></p>
          <details id="advanced-options"><summary>Answer options &amp; advanced settings</summary>
            <label for="format" id="format-label">Answer format
              <select id="format" name="presentation" aria-describedby="format-description">
                <option value="prose" title="Display the answer as readable prose with sources and coverage.">Prose</option>
                <option value="list" title="Display the answer, sources, and coverage as list items.">List</option>
                <option value="ascii_table" title="Display the answer, sources, and coverage in a plain-text table.">ASCII table</option>
                <option value="csv" title="Display the answer, sources, and coverage as comma-separated Type and Content rows.">CSV</option>
              </select><span class="note" id="format-description" aria-live="polite"></span>
            </label>
            <label for="time-budget" id="time-budget-label" hidden>Synthesis time budget (seconds)
              <input id="time-budget" type="number" min="30" max="7200" step="1" value="600">
              <span class="note">Applies to summaries, comparisons, and note preparation. Resume uses a fresh budget.</span>
            </label>
            <label class="checkbox-label" for="use-prepared" id="use-prepared-label"><input id="use-prepared" type="checkbox">
              <span>Use prepared notes for a focused answer (experimental, non-exhaustive)<br><span class="note">Uses notes from your saved preparation model and your saved answer model. Results can omit relevant text; verify sources.</span></span>
            </label>
            <label class="checkbox-label" for="fresh-synthesis" id="fresh-synthesis-label" hidden><input id="fresh-synthesis" type="checkbox">
              <span>Start from scratch<br><span class="note">Do not reuse or save synthesis checkpoints for this run. Existing checkpoints are preserved.</span></span>
            </label>
            <label class="checkbox-label" for="log-prompts"><input id="log-prompts" name="log_prompts" type="checkbox">
              <span>Log model request and response JSON for this query<br><span class="note">Includes your question, document excerpts, and model responses in the application log.</span></span>
            </label>
          </details>
          <div id="query-readiness" hidden>
            <p id="query-readiness-message" class="note" role="status"></p>
            <div class="buttons" id="query-readiness-actions" hidden><button class="button" type="button" data-go="processing">Open preparation</button><button class="button" id="select-ready" type="button">Use only ready selected documents</button><button class="button" id="use-visual-review" type="button" data-go="visual" hidden>Ask about page images</button></div>
          </div>
          <div class="buttons" id="query-actions"><button class="button primary" id="submit" type="submit">Ask</button><button class="link-button" id="reset-fields" type="button">Clear question &amp; options</button></div>
          <div id="batch-controls" hidden>
            <h2>Prepare for questions</h2><p class="note">Preparation is a separate task, never a surprise step during a question. Stop safely and resume later; keep the server running until the work finishes.</p>
            <div class="buttons"><button class="button primary" id="process-selected" type="submit">Prepare selected documents</button><button class="button" id="process-all" type="submit">Prepare entire library</button></div>
            <details><summary>Preparation options &amp; troubleshooting</summary>
            <label class="checkbox-label"><input id="include-notes" type="checkbox" checked><span>Prepare reusable notes using local AI defaults<br><span class="note">Optional. If notes fail, usable extraction and indexes can still be published with limitations.</span></span></label>
            <label class="checkbox-label"><input id="rebuild-index" type="checkbox"><span>Rebuild the search index (repair or configuration change)<br><span class="note">Invalidates readiness for all indexed documents. Reprocess the full repository afterward to restore it.</span></span></label>
            <label for="bulk-budget">Batch note-preparation budget per document (seconds)
              <input id="bulk-budget" type="number" min="30" max="7200" step="1" value="600">
              <span class="note">Both batch buttons use the saved preparation model. Existing current indexes and notes are reused; unavailable documents are reported. This may take a long time.</span>
            </label>
            <p class="note">Technical maintenance actions do not publish query readiness on their own.</p>
            <div class="buttons"><button class="button" type="button" data-mode="index">Repair search index</button><button class="button" type="button" data-mode="prepare">Prepare notes only</button></div>
            </details>
          </div>
          <p id="maintenance-notice" class="note" hidden>Technical maintenance selected. <button class="link-button" type="button" data-mode="process_selected">Return to normal preparation</button></p>
          <div class="examples" id="question-examples"><button class="example" type="button" data-question="What are the important dates in these documents?">Find important dates</button><button class="example" type="button" data-question="What responsibilities are described in these documents?">Understand responsibilities</button><button class="example" type="button" data-question="Summarize the important points in these documents." data-question-mode="summarize">Summarize important points</button></div>
        </div>
      </div>
      <aside><div class="card"><h2>Answers you can check</h2><p class="note">Ask about dates, terms, responsibilities, or other details. Open a source to see where the answer came from.</p><details><summary>Selected documents</summary><ul class="selected-list" id="selected-list"></ul></details><button class="link-button" type="button" data-choose-scope>Choose documents</button></div><div class="tip"><strong>Check important information</strong><br>Answers can miss context or contain mistakes. Verify the source before relying on an answer.</div></aside></div>
      <div data-result-slot="ask"></div>
    </section>
    <section data-view="synthesis" hidden aria-labelledby="synthesis-heading">
      <p class="eyebrow">Ask your documents</p><h1 id="synthesis-heading" tabindex="-1">Summarize &amp; compare</h1>
      <p class="note page-intro">Understand a document or compare two. Keep the sources close at hand.</p>
      <div class="scope"><div><strong>Your request will use</strong><span class="note scope-summary"></span></div><button class="link-button" type="button" data-choose-scope>Choose documents</button></div>
      <div class="workspace-grid"><div class="card" data-controls-slot="synthesis"><div class="mode-tabs"><button class="button" type="button" data-mode="summarize">Summarize</button><button class="button" type="button" data-mode="compare">Compare</button></div></div>
        <aside class="tip"><strong>Take your time</strong><br>Long documents can take time to process. Progress and cancellation remain available as you navigate.</aside></div>
      <div data-result-slot="synthesis"></div>
    </section>
    <section data-view="visual" hidden aria-labelledby="visual-heading">
      <p class="eyebrow">Ask your documents</p><h1 id="visual-heading" tabindex="-1">Visual review</h1>
      <p class="note page-intro">Review original page images with a qualified local vision model. Interpretations are unverified; compare them with the displayed pages.</p>
      <div class="scope"><div><strong>Pages to ask about</strong><span class="note scope-summary"></span></div><button class="link-button" type="button" data-choose-scope>Choose a document</button></div>
      <div class="workspace-grid"><div class="card" data-controls-slot="visual"></div>
        <aside>
          <div class="card">
            <h2>Page preview</h2>
            <p class="note">Previewing does not use a model or change the pages selected for review. Select the image to enlarge it.</p>
            <p id="preview-status" class="note" role="status" aria-live="polite">Select one PDF or single-frame image to preview.</p>
            <div id="preview-controls" hidden>
              <label for="preview-page">Preview page
                <input id="preview-page" type="number" min="1" step="1" value="1">
              </label>
              <div class="buttons"><button class="button" id="preview-go" type="button">Go to page</button><button class="button" id="preview-previous" type="button">Previous page</button><button class="button" id="preview-next" type="button">Next page</button></div>
            </div>
            <button id="preview-image" class="preview-trigger" type="button" aria-label="Open enlarged page preview" hidden></button>
          </div>
          <div class="tip"><strong>Verify what you see</strong><br>Visual review uses the stored original page images, not extracted text. The model's interpretation may be incorrect.</div>
        </aside></div>
      <div data-result-slot="visual"></div>
    </section>
    <section data-view="settings" hidden aria-labelledby="settings-heading">
      <p class="eyebrow">Setup</p><h1 id="settings-heading" tabindex="-1">Local AI settings</h1>
      <p class="note page-intro">Normal preparation and questions use these defaults automatically. Changes apply after saving and persist across server restarts.</p>
      <details class="card"><summary>Advanced model defaults</summary>
        <label for="model" id="model-label">Answers, summaries, and comparisons
          <select id="model" name="model" aria-describedby="model-description"></select>
          <span class="note" id="model-description" aria-live="polite"></span>
        </label>
        <label for="preparation-model">Reusable document notes
          <select id="preparation-model"></select>
          <span class="note">Recommended: qwen3.5:4b. Medical models cannot prepare notes.</span>
        </label>
        <p class="note">Question planning uses qwen3.5:4b; search embeddings use nomic-embed-text. Text extraction and Tesseract OCR, and page rendering, do not use a chat model. Calculations use code.</p>
        <p class="warning">Medical answer models are experimental and opt-in. They require clinician review and cannot use prepared notes.</p>
        <div class="buttons"><button class="button primary" type="button" id="save-model-settings">Save model defaults</button><button class="button" id="use-preparation-model" type="button">Use recommended preparation model</button></div>
        <p id="model-settings-status" class="note" role="status">Saved defaults are used until you save changes.</p>
      </details>
      <div class="card"><h2>Check local setup</h2>
        <p class="note">Missing models are reported, never silently replaced or downloaded. Install missing models in Ollama, then retry. Optional note failures do not discard usable extraction and indexes.</p>
        <div class="buttons"><button class="button" id="check-models" type="button">Check installed models</button><button class="button" id="qualify-vision" type="button">Qualify installed vision models</button></div>
        <p id="local-model-status" class="note" role="status">Visual questions require a benchmark-qualified installed model. Installation alone does not certify answer quality.</p>
      </div><div data-result-slot="settings"></div>
    </section>
  </form>
  <section id="result" class="card" aria-live="polite" aria-label="Latest result"></section>
</div>
</main>
</div>
<dialog id="scope-dialog" class="scope-dialog" aria-labelledby="scope-heading">
  <div class="page-head"><h2 id="scope-heading">Choose documents to ask</h2><button class="button" type="button" id="scope-close">Close</button></div>
  <p class="note">Your question uses only your selection. Files that aren't ready are never silently excluded.</p>
  <div id="scope-choices"></div>
  <div class="buttons"><button class="button primary" type="button" id="scope-apply">Use these documents</button><button class="button" type="button" id="scope-select-all">Select All</button><button class="button" type="button" id="scope-deselect-all">Deselect All</button><button class="button" type="button" id="scope-ready">Select ready documents</button></div>
</dialog>
<dialog id="preview-dialog" class="preview-dialog" aria-labelledby="preview-dialog-title" aria-describedby="preview-dialog-help">
  <div class="preview-dialog-header"><h2 id="preview-dialog-title">Page preview</h2><button class="button" id="preview-close" type="button">Close</button></div>
  <p id="preview-dialog-help" class="note">The full page fits by default. Zoom to see detail, then drag, scroll, or use the pan buttons.</p>
  <div class="buttons" aria-label="Page navigation">
    <button class="button" id="viewer-previous" type="button">Previous page</button>
    <label class="page-picker" for="viewer-page">Page <input id="viewer-page" type="number" min="1" step="1"></label>
    <span id="viewer-page-count"></span>
    <button class="button" id="viewer-go" type="button">Go to page</button>
    <button class="button" id="viewer-next" type="button">Next page</button>
  </div>
  <div class="buttons" aria-label="Preview controls">
    <button class="button" id="preview-zoom-out" type="button">Zoom out</button>
    <span id="preview-zoom-level" aria-live="polite">100%</span>
    <button class="button" id="preview-zoom-in" type="button">Zoom in</button>
    <button class="button" id="preview-zoom-reset" type="button">Reset zoom</button>
    <button class="button" id="preview-smaller" type="button">Smaller panel</button>
    <button class="button" id="preview-larger" type="button">Larger panel</button>
  </div>
  <div class="buttons" aria-label="Pan controls">
    <button class="button" type="button" data-pan-x="-120" data-pan-y="0">Pan left</button>
    <button class="button" type="button" data-pan-x="120" data-pan-y="0">Pan right</button>
    <button class="button" type="button" data-pan-x="0" data-pan-y="-120">Pan up</button>
    <button class="button" type="button" data-pan-x="0" data-pan-y="120">Pan down</button>
  </div>
  <p id="preview-dialog-status" class="note" role="status" hidden></p>
  <div id="preview-viewport" class="preview-viewport" tabindex="0" aria-label="Enlarged page; scroll or drag to pan">
    <img id="preview-enlarged" alt="" draggable="false">
  </div>
</dialog>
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
const preparationModelNode = document.querySelector("#preparation-model");
let modelSettings = {answer: "deepseek-r1:8b", preparation: "qwen3.5:4b"};
let modelSettingsDirty = false;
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
const activitySpinner = document.querySelector("#activity-spinner");
const activityTitle = document.querySelector("#activity-title");
const activityElapsed = document.querySelector("#activity-elapsed");
const activitySteps = document.querySelector("#activity-steps");
const previewStatus = document.querySelector("#preview-status");
const previewControls = document.querySelector("#preview-controls");
const previewPage = document.querySelector("#preview-page");
const previewImage = document.querySelector("#preview-image");
const previewPrevious = document.querySelector("#preview-previous");
const previewNext = document.querySelector("#preview-next");
const previewDialog = document.querySelector("#preview-dialog");
const previewViewport = document.querySelector("#preview-viewport");
const previewEnlarged = document.querySelector("#preview-enlarged");
const previewDialogStatus = document.querySelector("#preview-dialog-status");
const previewZoomLevel = document.querySelector("#preview-zoom-level");
const viewerPrevious = document.querySelector("#viewer-previous");
const viewerNext = document.querySelector("#viewer-next");
const viewerPage = document.querySelector("#viewer-page");
const viewerPageCount = document.querySelector("#viewer-page-count");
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
let previewDocument = null;
let previewRequest = 0;
let activeRequest = null;
const requestStorageKey = "archive-it-active-request";

function progressDescription(message) {
  const document = message.match(/^Document (\\d+)\\/(\\d+): (.+)$/);
  if (document) return `Document ${document[1]} of ${document[2]}: ${progressDescription(document[3])}`;
  const call = message.match(/^([^:]+): batch (.+), request (\\d+), attempt (\\d+)\\/(\\d+); active model=(.+)$/);
  if (call) {
    const stage = call[1] === "answer" ? (call[4] === "1" ? "Generating an answer" : "Retrying the answer")
      : call[1] === "input" ? "Processing a document batch"
      : call[1].startsWith("reduce_") ? "Combining document batches"
      : call[1] === "final" ? "Preparing the final result" : `Processing ${call[1]}`;
    return `${stage} (batch ${call[2]}; attempt ${call[4]} of ${call[5]})`;
  }
  const synthesis = message.match(/^synthesis ([^:]+): (\\d+)\\/(\\d+) batches; (.+)$/);
  if (synthesis) {
    const stage = synthesis[1] === "input" ? "Processing document batches"
      : synthesis[1].startsWith("reduce_") ? "Combining document batches"
      : synthesis[1] === "final" ? "Preparing the final result"
      : synthesis[1] === "completed" ? "Synthesis completed" : "Synthesis progress";
    return `${stage}: ${synthesis[2]} of ${synthesis[3]} batches; ${synthesis[4]}`;
  }
  if (message.startsWith("planning;")) return "Understanding your question";
  if (message === "retrieving evidence") return "Finding evidence";
  if (message === "retrieving keyword/vector passages") return "Searching document passages";
  if (message === "indexing selected document versions") return "Indexing selected documents";
  if (message === "checking search index") return "Organizing information for questions";
  if (message === "checking prepared notes") return "Preparing reusable document notes";
  if (message === "extracting text and OCR where needed") return "Reading text and scanned pages";
  return message;
}

function showActivitySteps(history, current) {
  activitySteps.replaceChildren();
  const visible = current ? history.slice(-5, -1) : history.slice(-4);
  for (const [index, message] of visible.entries()) {
    const item = document.createElement("li");
    const last = !current && index === visible.length - 1;
    item.textContent = `${last ? "Last update" : "Earlier"}: ${message}`;
    activitySteps.append(item);
  }
  activitySteps.hidden = visible.length === 0;
}

function elapsedSeconds(request) {
  return request.elapsedBase + (performance.now() - request.elapsedAt) / 1000;
}

function updateElapsed(request) {
  if (activeRequest !== request) return;
  if (request.elapsedBase === null) {
    activityElapsed.textContent = "Elapsed: checking...";
  } else {
    const seconds = Math.floor(elapsedSeconds(request));
    activityElapsed.textContent = `Elapsed: ${Math.floor(seconds / 60)}m ${seconds % 60}s`;
  }
}

function finishTracking(request) {
  if (activeRequest !== request) return;
  clearInterval(request.progressTimer);
  sessionStorage.removeItem(requestStorageKey);
  activeRequest = null;
  activitySpinner.hidden = true;
  activityTitle.hidden = true;
  activityElapsed.hidden = true;
  if (request.history) showActivitySteps(request.history, false);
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
  for (const button of document.querySelectorAll("#choose-files, #scope-apply, #scope-select-all, #scope-deselect-all, #scope-ready, #save-model-settings, #use-preparation-model, [data-choose-scope], [data-mode], [data-question]")) {
    button.disabled = false;
  }
  renderQueryReadiness();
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
    if (activeRequest !== request) return;
    request.elapsedBase = request.elapsedBase === null ? data.elapsed_seconds
      : Math.max(elapsedSeconds(request), data.elapsed_seconds);
    request.elapsedAt = performance.now();
    updateElapsed(request);
    if (activeRequest === request && !request.cancelling) {
      activityTitle.textContent = request.detached ? "Reconnected to running request"
        : request.isPicker ? "Waiting for folder selection" : "Working locally";
      const message = progressDescription(data.progress);
      if (statusNode.textContent !== message) statusNode.textContent = message;
      const historyKey = JSON.stringify(data.history);
      if (request.historyKey !== historyKey || request.progressUnavailable) {
        request.history = data.history;
        request.historyKey = historyKey;
        request.progressUnavailable = false;
        showActivitySteps(data.history, true);
      }
    }
    if ((request.isProcessing || request.detached) && !request.refreshingOptions) {
      request.refreshingOptions = true;
      try {
        await loadOptions();
      } finally {
        request.refreshingOptions = false;
      }
    }
  } catch (error) {
    if (activeRequest === request && !request.cancelling) {
      activityTitle.textContent = "Progress unavailable";
      request.progressUnavailable = true;
      if (request.history) showActivitySteps(request.history, false);
      statusNode.textContent = error instanceof Error ? error.message : "Could not read request progress.";
    }
  }
}

function startTracking(request) {
  sessionStorage.setItem(requestStorageKey, request.id);
  activeRequest = request;
  activitySpinner.hidden = false;
  activityTitle.hidden = false;
  activityTitle.textContent = request.detached ? "Checking previous request" :
    request.isPicker ? "Waiting for your file or folder selection" : "Working locally";
  request.elapsedBase = request.detached ? null : 0;
  request.elapsedAt = performance.now();
  activityElapsed.hidden = false;
  updateElapsed(request);
  activitySteps.replaceChildren();
  activitySteps.hidden = true;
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
  for (const button of document.querySelectorAll("#choose-files, #scope-apply, #scope-select-all, #scope-deselect-all, #scope-ready, #save-model-settings, #use-preparation-model, [data-choose-scope], [data-mode], [data-question]")) {
    button.disabled = true;
  }
  request.progressTimer = setInterval(() => {
    updateElapsed(request);
    void pollProgress(request);
  }, 1000);
}

pagesNode.addEventListener("input", () => { pageEdit++; });

let previewZoom = 100;
let previewDrag = null;
let previewDialogRequest = 0;
let sourceRequest = 0;
let directSource = false;
function fitPreviewPage() {
  if (!previewDialog.open || previewEnlarged.hidden || !previewEnlarged.naturalWidth || !previewEnlarged.naturalHeight) return;
  const scale = Math.min(previewViewport.clientWidth / previewEnlarged.naturalWidth,
                         previewViewport.clientHeight / previewEnlarged.naturalHeight);
  const width = previewEnlarged.naturalWidth * scale * previewZoom / 100;
  previewEnlarged.style.width = `${width >= 1 ? Math.floor(width) : width}px`;
}
function setPreviewZoom(value) {
  previewZoom = Math.max(50, Math.min(400, value));
  previewZoomLevel.textContent = `${previewZoom}%`;
  document.querySelector("#preview-zoom-out").disabled = previewZoom === 50;
  document.querySelector("#preview-zoom-in").disabled = previewZoom === 400;
  fitPreviewPage();
}
function updateViewerPage() {
  const {page, count} = previewDocument;
  viewerPage.value = String(page);
  viewerPage.max = String(count);
  viewerPageCount.textContent = `of ${count}`;
  viewerPrevious.disabled = page === 1;
  viewerNext.disabled = page === count;
}
function loadEnlargedPreview(image, request) {
  previewDialogRequest = request;
  previewEnlarged.hidden = true;
  previewEnlarged.alt = image.alt;
  previewEnlarged.src = image.src;
  setPreviewZoom(100);
}
new ResizeObserver(fitPreviewPage).observe(previewViewport);

previewImage.addEventListener("click", () => {
  const image = previewImage.querySelector("img");
  if (!image || image.hidden) return;
  previewDialog.showModal();
  updateViewerPage();
  previewDialogStatus.textContent = "Loading page...";
  previewDialogStatus.hidden = false;
  loadEnlargedPreview(image, previewRequest);
  previewViewport.scrollLeft = 0;
  previewViewport.scrollTop = 0;
});
document.querySelector("#preview-close").addEventListener("click", () => previewDialog.close());
previewDialog.addEventListener("keydown", event => {
  if (event.key === "Escape") {
    event.preventDefault();
    previewDialog.close();
  }
});
previewDialog.addEventListener("close", () => {
  previewDrag = null;
  previewDialogRequest = 0;
  previewEnlarged.removeAttribute("src");
  if (directSource) { directSource = false; void updateVisualPages(); }
});
previewEnlarged.addEventListener("load", () => {
  if (!previewDialog.open || previewDialogRequest !== previewRequest) return;
  previewEnlarged.hidden = false;
  previewDialogStatus.hidden = true;
  fitPreviewPage();
});
previewEnlarged.addEventListener("error", () => {
  if (!previewDialog.open || previewDialogRequest !== previewRequest) return;
  previewDialogStatus.textContent = "Could not load the enlarged preview. Close it and try again.";
  previewDialogStatus.hidden = false;
});
viewerPrevious.addEventListener("click", () => showPreviewPage(previewDocument.page - 1));
viewerNext.addEventListener("click", () => showPreviewPage(previewDocument.page + 1));
function goToViewerPage() {
  const page = Number(viewerPage.value);
  if (!Number.isSafeInteger(page) || page < 1 || page > previewDocument.count) {
    previewDialogStatus.textContent = `Enter a page from 1 to ${previewDocument.count}.`;
    previewDialogStatus.hidden = false;
    return;
  }
  showPreviewPage(page);
}
document.querySelector("#viewer-go").addEventListener("click", goToViewerPage);
viewerPage.addEventListener("keydown", event => {
  if (event.key === "Enter") {
    event.preventDefault();
    goToViewerPage();
  }
});
document.querySelector("#preview-zoom-out").addEventListener("click", () => setPreviewZoom(previewZoom - 25));
document.querySelector("#preview-zoom-in").addEventListener("click", () => setPreviewZoom(previewZoom + 25));
document.querySelector("#preview-zoom-reset").addEventListener("click", () => setPreviewZoom(100));
for (const [id, delta] of [["#preview-smaller", -120], ["#preview-larger", 120]]) {
  document.querySelector(id).addEventListener("click", () => {
    const bounds = previewDialog.getBoundingClientRect();
    previewDialog.style.width = `${bounds.width + delta}px`;
    previewDialog.style.height = `${bounds.height + delta}px`;
  });
}
for (const button of previewDialog.querySelectorAll("[data-pan-x]")) {
  button.addEventListener("click", () => {
    previewViewport.scrollBy(Number(button.dataset.panX), Number(button.dataset.panY));
  });
}
previewViewport.addEventListener("pointerdown", event => {
  if (event.button !== 0) return;
  previewDrag = {id: event.pointerId, x: event.clientX, y: event.clientY,
    left: previewViewport.scrollLeft, top: previewViewport.scrollTop};
  previewViewport.setPointerCapture(event.pointerId);
  event.preventDefault();
});
previewViewport.addEventListener("pointermove", event => {
  if (!previewDrag || previewDrag.id !== event.pointerId) return;
  previewViewport.scrollLeft = previewDrag.left - (event.clientX - previewDrag.x);
  previewViewport.scrollTop = previewDrag.top - (event.clientY - previewDrag.y);
});
for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
  previewViewport.addEventListener(name, event => {
    if (previewDrag && previewDrag.id === event.pointerId) previewDrag = null;
  });
}

function clearVisualPreview(message) {
  previewRequest++;
  previewDocument = null;
  if (previewDialog.open) previewDialog.close();
  previewControls.hidden = true;
  previewImage.hidden = true;
  previewImage.replaceChildren();
  previewStatus.textContent = message;
}

function showPreviewPage(page) {
  if (!previewDocument) return;
  const {id, version, count} = previewDocument;
  if (!Number.isSafeInteger(page) || page < 1 || page > count) {
    previewStatus.textContent = `Enter a preview page from 1 to ${count}.`;
    return;
  }
  previewDocument.page = page;
  previewPage.value = String(page);
  previewPrevious.disabled = page === 1;
  previewNext.disabled = page === count;
  const request = ++previewRequest;
  if (previewDialog.open) {
    previewDialogRequest = 0;
    previewEnlarged.hidden = true;
    previewDialogStatus.textContent = `Loading page ${page} of ${count}...`;
    previewDialogStatus.hidden = false;
    updateViewerPage();
  }
  const image = document.createElement("img");
  image.className = "page-preview";
  image.alt = `Original document page ${page}`;
  image.hidden = true;
  previewImage.hidden = true;
  previewImage.replaceChildren(image);
  previewStatus.textContent = `Loading page ${page} of ${count}...`;
  image.addEventListener("load", () => {
    if (request !== previewRequest) return;
    image.hidden = false;
    previewImage.hidden = false;
    previewStatus.textContent = `Showing page ${page} of ${count}.`;
    if (previewDialog.open) {
      previewViewport.scrollLeft = 0;
      previewViewport.scrollTop = 0;
      loadEnlargedPreview(image, request);
    }
  });
  image.addEventListener("error", () => {
    if (request !== previewRequest) return;
    previewStatus.textContent = "Could not load the preview. The document may have changed; reselect it or try again.";
    if (previewDialog.open) {
      previewDialogStatus.textContent = previewStatus.textContent;
      previewDialogStatus.hidden = false;
    }
  });
  const params = new URLSearchParams({document_id: id, version: String(version), page: String(page)});
  image.src = `/api/visual-preview?${params}`;
}

document.querySelector("#preview-go").addEventListener("click", () => showPreviewPage(Number(previewPage.value)));
previewPrevious.addEventListener("click", () => {
  if (previewDocument) showPreviewPage(previewDocument.page - 1);
});
previewNext.addEventListener("click", () => {
  if (previewDocument) showPreviewPage(previewDocument.page + 1);
});
previewPage.addEventListener("keydown", event => {
  if (event.key === "Enter") {
    event.preventDefault();
    showPreviewPage(Number(previewPage.value));
  }
});

async function updateVisualPages() {
  if (directSource && previewDialog.open) return;
  const request = ++pageRequest;
  if (actionNode.value !== "visual_review") return;
  const selected = [...documentsNode.selectedOptions];
  if (selected.length !== 1) {
    pagesNode.value = "";
    pageDocument = null;
    maxVisualPages = 0;
    pageCountNode.textContent = "Select exactly one document for visual review.";
    clearVisualPreview("Select one PDF or single-frame image to preview.");
    return;
  }
  const id = selected[0].value;
  const changed = pageDocument !== id;
  if (changed) {
    pagesNode.value = "";
    pageDocument = null;
    clearVisualPreview("Loading preview...");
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
    if (!previewDocument || previewDocument.id !== id || previewDocument.version !== data.version_id) {
      previewDocument = {id, version: data.version_id, count: data.page_count, page: 1};
      previewPage.max = String(data.page_count);
      previewControls.hidden = false;
      showPreviewPage(1);
    }
  } catch (error) {
    if (request !== pageRequest) return;
    pageDocument = null;
    maxVisualPages = 0;
    pageCountNode.textContent = error instanceof Error ? error.message : "Could not determine page count.";
    clearVisualPreview(pageCountNode.textContent);
  }
}

modelNode.addEventListener("change", () => {
  modelSettingsDirty = true;
  medicalNoticeNode.hidden = actionNode.value === "visual_review"
    || modelSettings.answer !== medicalNoticeNode.dataset.model;
  renderProcessingStatus();
  document.querySelector("#model-settings-status").textContent = "Unsaved changes. Save model defaults to apply them.";
});
preparationModelNode.addEventListener("change", () => {
  modelSettingsDirty = true;
  document.querySelector("#model-settings-status").textContent = "Unsaved changes. Save model defaults to apply them.";
});

function updateQuestionRequirement() {
  questionNode.required = !["index", "prepare", "process_selected"].includes(actionNode.value);
  questionNode.disabled = !questionNode.required;
  document.querySelector("#question-label").hidden = !questionNode.required;
  const visual = actionNode.value === "visual_review";
  formatNode.disabled = ["index", "prepare", "process_selected"].includes(actionNode.value) || visual;
  formatLabel.hidden = visual || ["index", "prepare", "process_selected"].includes(actionNode.value);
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
  medicalNoticeNode.hidden = visual || modelSettings.answer !== medicalNoticeNode.dataset.model;
}
actionNode.addEventListener("change", updateQuestionRequirement);
actionNode.addEventListener("change", updateVisualPages);
documentsNode.addEventListener("change", updateVisualPages);
updateQuestionRequirement();

const pageActions = {
  ask: ["ask", "search"],
  synthesis: ["summarize", "compare"],
  processing: ["process_selected", "index", "prepare"],
  visual: ["visual_review"]
};
const pageLabels = {
  overview: "Overview",
  documents: "Library / Documents", import: "Library / Import",
  processing: "Library / Preparation & activity", ask: "Ask / Ask documents",
  synthesis: "Ask / Summarize & compare", visual: "Ask / Visual review", settings: "Setup / Settings"
};
const selectedActions = {ask: "ask", synthesis: "summarize", processing: "process_selected", visual: "visual_review"};
let currentPage = "overview";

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
  arrangeWorkspace(page);
  if (pageActions[page]) {
    document.querySelector(`[data-controls-slot="${page}"]`).append(sharedControls);
    for (const option of actionNode.options) {
      option.hidden = !pageActions[page].includes(option.value);
      option.disabled = option.hidden;
    }
    actionNode.value = selectedActions[page];
    document.querySelector("#action-label").hidden = page === "visual";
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

function arrangeWorkspace(page) {
  sourceRequest++;
  const summary = document.querySelector("#archive-summary");
  const summarySlot = document.querySelector(`[data-summary-slot="${page}"]`);
  summary.hidden = !summarySlot;
  if (summarySlot) summarySlot.append(summary);
  const resultSlot = document.querySelector(`[data-result-slot="${page}"]`);
  const domain = ["processing", "settings", "import"].includes(page) ? page : "ask";
  resultNode.hidden = !resultSlot || resultNode.dataset.domain !== domain;
  if (resultSlot) resultSlot.append(resultNode);
}

async function openOriginalSource(id, page = 1, expectedVersion = null) {
  const request = ++sourceRequest;
  statusNode.textContent = "Opening the original source...";
  try {
    const response = await fetch(`/api/visual-pages?document_id=${encodeURIComponent(id)}`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not open this source.");
    if (request !== sourceRequest) return;
    if (expectedVersion !== null && data.version_id !== expectedVersion) {
      throw new Error("This document changed after the answer. Ask again to get current sources.");
    }
    if (!Number.isSafeInteger(page) || page < 1 || page > data.page_count) {
      throw new Error("The cited page is not available in this document version.");
    }
    previewDocument = {id, version: data.version_id, count: data.page_count, page};
    document.querySelector("#preview-dialog-title").textContent =
      documentOptions.find(entry => entry.id === id)?.filename || "Original source";
    previewPage.max = String(data.page_count);
    directSource = true;
    if (!previewDialog.open) previewDialog.showModal();
    previewDialogStatus.textContent = "Loading the full page...";
    previewDialogStatus.hidden = false;
    updateViewerPage();
    showPreviewPage(page);
    statusNode.textContent = "Source viewer opened. Check the original page against the answer.";
  } catch (error) {
    if (request !== sourceRequest) return;
    statusNode.textContent = error instanceof Error ? error.message : "Could not open the original source.";
  }
}

function renderOverview() {
  const ready = documentOptions.filter(entry => ["ready", "ready_with_limitations"].includes(entry.processing.state));
  const pending = documentOptions.filter(entry => !["ready", "ready_with_limitations"].includes(entry.processing.state));
  const empty = documentOptions.length === 0;
  document.querySelector("#overview-heading").textContent = empty ? "Your documents. Clear answers."
    : ready.length ? "Welcome back to your archive." : "Let's get your documents ready.";
  document.querySelector("#overview-intro").textContent = empty
    ? "Find answers, understand details, and compare documents—with sources you can check. Add your files, prepare them, then ask."
    : `${ready.length} of ${documentOptions.length} documents are prepared. Add more whenever you need, or pick up where you left off.`;
  const primary = document.querySelector("#overview-primary");
  primary.dataset.go = empty ? "import" : ready.some(entry => entry.processing.text_ready) ? "ask" : "documents";
  primary.textContent = empty ? "Add documents" : primary.dataset.go === "ask" ? "Ask your documents" : "Review your library";
  document.querySelector("#overview-attention").hidden = !pending.length;
  document.querySelector("#overview-attention-message").textContent =
    `${pending.length} document(s) need preparation or attention. Ready documents remain available. A question never starts preparation unexpectedly.`;
  document.querySelector("#prepare-waiting").disabled =
    !documentOptions.some(entry => ["awaiting_processing", "update_pending"].includes(entry.processing.state));
}

function openScope() {
  const choices = document.querySelector("#scope-choices");
  choices.replaceChildren();
  const selected = new Set([...documentsNode.selectedOptions].map(option => option.value));
  for (const entry of documentOptions) {
    const label = document.createElement("label");
    label.className = "scope-choice";
    const input = document.createElement("input");
    input.type = "checkbox"; input.value = entry.id;
    input.checked = selected.has(entry.id);
    input.disabled = !(entry.selectable ?? entry.available);
    const text = document.createElement("span");
    addText(text, "strong", entry.filename);
    addStatusBadge(text, documentStatus(entry));
    label.append(input, text); choices.append(label);
  }
  if (!documentOptions.length) addText(choices, "p", "Add documents to your library first.", "note");
  document.querySelector("#scope-dialog").showModal();
}

function updateActionPresentation() {
  const action = actionNode.value;
  const labels = {ask: "Ask", search: "Find passages", summarize: "Summarize documents", compare: "Compare documents",
    visual_review: "Ask about pages", index: "Update search index", prepare: "Prepare notes"};
  submitButton.textContent = labels[action] || "Prepare documents";
  document.querySelector("#action-label").hidden = true;
  document.querySelector("#query-actions").hidden = currentPage === "processing" && action === "process_selected";
  document.querySelector("#maintenance-notice").hidden = currentPage !== "processing" || action === "process_selected";
  document.querySelector("#question-examples").hidden = !["ask", "synthesis"].includes(currentPage);
  for (const button of document.querySelectorAll("[data-mode]")) {
    button.setAttribute("aria-pressed", String(button.dataset.mode === action));
  }
}
actionNode.addEventListener("change", updateActionPresentation);
document.addEventListener("click", event => {
  const button = event.target.closest("button");
  if (!button || button.disabled) return;
  if (button.hasAttribute("data-choose-scope")) openScope();
  if (button.dataset.mode) {
    if (!pageActions[currentPage]?.includes(button.dataset.mode)) return;
    actionNode.value = button.dataset.mode;
    actionNode.dispatchEvent(new Event("change"));
  }
  if (button.dataset.question) {
    if (button.dataset.questionMode === "summarize") {
      selectedActions.synthesis = "summarize";
      navigate("synthesis");
    }
    questionNode.value = button.dataset.question;
    questionNode.focus();
  }
});
document.querySelector("#scope-close").addEventListener("click", () => document.querySelector("#scope-dialog").close());
document.querySelector("#scope-dialog").addEventListener("keydown", event => {
  if (event.key === "Escape") { event.preventDefault(); event.currentTarget.close(); }
});
document.querySelector("#scope-select-all").addEventListener("click", () => {
  for (const input of document.querySelectorAll("#scope-choices input")) input.checked = !input.disabled;
});
document.querySelector("#scope-deselect-all").addEventListener("click", () => {
  for (const input of document.querySelectorAll("#scope-choices input")) input.checked = false;
});
document.querySelector("#scope-apply").addEventListener("click", () => {
  if (activeRequest) { statusNode.textContent = "Finish or cancel the current request before changing question scope."; return; }
  const selected = new Set([...document.querySelectorAll("#scope-choices input:checked")].map(input => input.value));
  for (const option of documentsNode.options) option.selected = selected.has(option.value);
  documentsNode.dispatchEvent(new Event("change"));
  resultNode.replaceChildren();
  document.querySelector("#scope-dialog").close();
});
document.querySelector("#scope-ready").addEventListener("click", () => {
  let count = 0;
  for (const input of document.querySelectorAll("#scope-choices input")) {
    const entry = documentOptions.find(entry => entry.id === input.value);
    input.checked = !input.disabled && count < (currentPage === "visual" ? 1 : 100)
      && (currentPage === "processing" ? !["ready", "ready_with_limitations"].includes(entry.processing.state) : readyForAction(entry));
    if (input.checked) count++;
  }
});
document.querySelector("#prepare-waiting").addEventListener("click", () => {
  for (const option of documentsNode.options) {
    option.selected = documentOptions.some(entry => entry.id === option.value
      && ["awaiting_processing", "update_pending"].includes(entry.processing.state));
  }
  documentsNode.dispatchEvent(new Event("change"));
  selectedActions.processing = "process_selected";
  navigate("processing");
});

function documentStatus(entry) {
  const state = entry.processing?.state || "awaiting_processing";
  const statuses = {
    ready: {icon: "✓", label: "Ready", tone: "ready"},
    ready_with_limitations: {icon: "⚠", label: "Ready with limitations", tone: "warning"},
    processing: {icon: "↻", label: "Getting ready", tone: "processing"},
    awaiting_processing: {icon: "⏳", label: "Waiting to prepare", tone: "waiting"},
    update_pending: {icon: "↻", label: "Update found", tone: "warning"},
    failed: {icon: "✕", label: "Couldn't prepare", tone: "failed"}
  };
  return statuses[state] || {icon: "?", label: "Status unavailable", tone: "waiting"};
}

function addStatusBadge(parent, status) {
  const badge = document.createElement("span");
  badge.className = `status-badge status-${status.tone}`;
  const icon = addText(badge, "span", status.icon, "status-icon");
  icon.setAttribute("aria-hidden", "true");
  addText(badge, "span", status.label);
  parent.append(badge);
}

function completionLabel(timestamp) {
  if (!timestamp) return "Completion time not recorded";
  const date = new Date(timestamp);
  return Number.isNaN(date.getTime()) ? "Completion time unavailable" : date.toLocaleString();
}

function addDocumentStatus(parent, entry) {
  addStatusBadge(parent, documentStatus(entry));
  const processing = entry.processing;
  if (!processing) return;
  const ready = ["ready", "ready_with_limitations"].includes(processing.state);
  const capabilities = [];
  if (ready && processing.text_ready) capabilities.push("Text-query ready");
  if (ready && processing.visual_ready) capabilities.push("Visual pages ready");
  if (capabilities.length) addText(parent, "span", capabilities.join(" · "), "note");
  if (processing.state === "processing") addText(parent, "span", `Current step: ${processing.stage}`, "note");
  if (processing.completed_at) {
    const time = addText(parent, "time", `Last processed: ${completionLabel(processing.completed_at)}`, "note document-metadata");
    time.dateTime = processing.completed_at;
  } else if (ready) {
    addText(parent, "span", completionLabel(null), "note");
  }
  if (processing.error) {
    const details = document.createElement("details");
    addText(details, "summary", "Preparation details");
    addText(details, "p", processing.error, "warning document-metadata");
    parent.append(details);
  }
  if (processing.limitations.length) {
    const details = document.createElement("details");
    addText(details, "summary", "What needs review?");
    addText(details, "p", processing.limitations.join("; "), "warning");
    parent.append(details);
  }
}

function renderArchiveSummary() {
  const counts = document.querySelector("#archive-counts");
  counts.replaceChildren();
  const groups = [
    ["ready", "Ready"], ["ready_with_limitations", "Ready with limitations"],
    ["processing", "Getting ready"], ["needs_processing", "Waiting to prepare"], ["failed", "Couldn't prepare"]
  ];
  for (const [state, label] of groups) {
    const count = documentOptions.filter(entry => state === "needs_processing"
      ? !["ready", "ready_with_limitations", "processing", "failed"].includes(entry.processing.state)
      : entry.processing.state === state).length;
    const card = document.createElement("div");
    card.className = "archive-count";
    addText(card, "strong", String(count));
    const status = documentStatus({processing: {state: state === "needs_processing" ? "awaiting_processing" : state}});
    addStatusBadge(card, {...status, label});
    counts.append(card);
  }
  const prepared = documentOptions.filter(entry => ["ready", "ready_with_limitations"].includes(entry.processing.state));
  const total = documentOptions.length;
  const message = !total
    ? "No documents in the archive yet. Import files to begin."
    : prepared.length === total ? `All ${total} documents are prepared. Review any limitations in Documents.`
    : `${prepared.length} of ${total} documents are prepared. ${total - prepared.length} ${
      total - prepared.length === 1 ? "still needs" : "still need"} preparation or attention.`;
  const messageNode = document.querySelector("#archive-summary-message");
  if (messageNode.textContent !== message) messageNode.textContent = message;
  document.querySelector("#archive-capabilities").textContent =
    `Text-query ready: ${prepared.filter(entry => entry.processing.text_ready).length} · Visual pages ready: ${prepared.filter(entry => entry.processing.visual_ready).length}. Visual questions also require a qualified installed model.`;
  const completed = documentOptions.map(entry => entry.processing.completed_at).filter(Boolean).sort();
  const unknown = prepared.filter(entry => !entry.processing.completed_at).length;
  document.querySelector("#archive-completed").textContent = completed.length
    ? `Latest successful document processing: ${completionLabel(completed.at(-1))}.${unknown ? ` ${unknown} prepared document(s) have no recorded completion time.` : ""}`
    : unknown ? "Completion time was not recorded for previously prepared documents."
    : "No successful processing completion recorded yet.";
}

function renderDocumentChoices() {
  const choices = document.querySelector("#document-choices");
  choices.replaceChildren();
  const term = document.querySelector("#document-search").value.toLocaleLowerCase();
  const filter = document.querySelector("#document-filter").value;
  const entries = documentOptions.filter(entry => entry.filename.toLocaleLowerCase().includes(term)
    && (filter === "all" || (filter === "ready" ? ["ready", "ready_with_limitations"].includes(entry.processing.state)
      : !["ready", "ready_with_limitations"].includes(entry.processing.state))));
  for (const entry of entries) {
    const label = document.createElement("div");
    label.className = "document-choice";
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = entry.id;
    checkbox.setAttribute("aria-label", `Select ${entry.filename}`);
    checkbox.disabled = !(entry.selectable ?? entry.available);
    checkbox.checked = [...documentsNode.selectedOptions].some(option => option.value === entry.id);
    checkbox.addEventListener("change", () => {
      const option = [...documentsNode.options].find(item => item.value === entry.id);
      option.selected = checkbox.checked;
      documentsNode.dispatchEvent(new Event("change"));
    });
    const text = document.createElement("span");
    if (entry.previewable) {
      const source = addText(text, "button", entry.filename, "link-button document-name");
      source.type = "button";
      source.addEventListener("click", () => openOriginalSource(entry.id));
    } else addText(text, "strong", entry.filename, "document-name");
    addDocumentStatus(text, entry);
    const mark = addText(label, "span", "▤", "file-mark");
    mark.setAttribute("aria-hidden", "true");
    const action = addText(label, "button", ["ready", "ready_with_limitations"].includes(entry.processing.state)
      ? "Ask" : entry.processing.state === "processing" ? "View activity" : entry.processing.state === "failed" ? "Retry" : "Prepare", "button");
    action.type = "button";
    action.addEventListener("click", () => {
      if (activeRequest) { statusNode.textContent = "Finish or cancel the current request first."; return; }
      for (const option of documentsNode.options) option.selected = option.value === entry.id;
      documentsNode.dispatchEvent(new Event("change"));
      if (["ready", "ready_with_limitations"].includes(entry.processing.state)) {
        resultNode.replaceChildren();
        navigate(entry.processing.text_ready ? "ask" : "visual");
      } else {
        selectedActions.processing = "process_selected";
        navigate("processing");
        if (entry.processing.state !== "processing") form.requestSubmit(processSelectedButton);
      }
    });
    label.replaceChildren(checkbox, mark, text, action);
    choices.append(label);
  }
  if (!documentOptions.length) {
    addText(choices, "h2", "Your library starts here", "empty-library");
    addText(choices, "p", "Add an agreement, notes, a report, or another document you want to understand.", "note");
  } else if (!entries.length) addText(choices, "p", "No documents match this filter.", "note");
  document.querySelector("#selection-count").textContent = `${documentsNode.selectedOptions.length} selected`;
}
document.querySelector("#document-search").addEventListener("input", renderDocumentChoices);
document.querySelector("#document-filter").addEventListener("change", renderDocumentChoices);
documentsNode.addEventListener("change", () => {
  document.querySelector("#selection-count").textContent = `${documentsNode.selectedOptions.length} selected`;
});

function setAllDocumentsSelected(selected) {
  for (const option of documentsNode.options) option.selected = selected && !option.disabled;
  documentsNode.dispatchEvent(new Event("change"));
}
document.querySelector("#select-all").addEventListener("click", () => setAllDocumentsSelected(true));
document.querySelector("#deselect-all").addEventListener("click", () => setAllDocumentsSelected(false));

function renderProcessingStatus() {
  processingStatusNode.replaceChildren();
  renderArchiveSummary();
  renderOverview();
  for (const entry of documentOptions) {
    const index = entry.processing.index_saved ? "saved" : "not indexed";
    const notes = entry.processing.note_models.includes(modelSettings.preparation) ? "saved" : "not saved";
    const extraction = entry.extraction_status;
    const latest = entry.latest_attempt_status === "failed"
      ? `; latest import failed: ${entry.latest_attempt_reason}` : "";
    const details = entry.available
      ? `extraction: ${extraction}; index: ${index}; notes for ${modelSettings.preparation}: ${notes}`
      : "no successfully extracted version";
    const item = document.createElement("li");
    addText(item, "strong", entry.filename, "document-metadata");
    addDocumentStatus(item, entry);
    const technical = document.createElement("details");
    addText(technical, "summary", "Technical details");
    addText(technical, "p", `${details}${latest}`, "note");
    item.append(technical);
    processingStatusNode.append(item);
  }
  if (!documentOptions.length) addText(processingStatusNode, "li", "No documents in the catalogue.");
  renderQueryReadiness();
}

function renderQueryReadiness() {
  const selected = new Set([...documentsNode.selectedOptions].map(option => option.value));
  const documents = documentOptions.filter(entry => selected.has(entry.id));
  const blocked = documents.filter(entry => !readyForAction(entry));
  const query = ["ask", "search", "summarize", "compare", "visual_review"].includes(actionNode.value);
  const invalidSize = actionNode.value === "visual_review" ? documents.length !== 1 : documents.length > 100;
  const container = document.querySelector("#query-readiness");
  container.hidden = !query;
  submitButton.disabled = Boolean(activeRequest) || (query && (!documents.length || blocked.length > 0 || invalidSize));
  document.querySelector("#query-readiness-message").textContent = invalidSize && documents.length
    ? actionNode.value === "visual_review" ? "Choose one document for questions about page images."
      : "Choose at most 100 documents per question. Change your document selection to continue."
    : blocked.length
    ? `Prepare these documents before asking: ${blocked.map(entry => entry.filename).join(", ")}. Open Preparation & activity to see what needs attention.`
    : documents.length ? "Ready for questions. Your answer will include sources you can check."
    : "Choose documents before asking a question.";
  document.querySelector("#query-readiness-actions").hidden = !blocked.length;
  document.querySelector("#use-visual-review").hidden = documents.length !== 1
    || !documents[0].processing.visual_ready || actionNode.value === "visual_review";
}
function readyForAction(entry) {
  const capability = actionNode.value === "visual_review" ? "visual_ready" : "text_ready";
  return entry.processing.state.startsWith("ready") && entry.processing[capability];
}
documentsNode.addEventListener("change", renderQueryReadiness);
actionNode.addEventListener("change", renderQueryReadiness);
document.querySelector("#select-ready").addEventListener("click", () => {
  const ready = new Set(documentOptions.filter(readyForAction).map(entry => entry.id));
  for (const option of documentsNode.options) option.selected = option.selected && ready.has(option.value);
  documentsNode.dispatchEvent(new Event("change"));
});

let optionsRequest = 0;
async function loadOptions() {
  const request = ++optionsRequest;
  const selectedDocuments = new Set([...documentsNode.selectedOptions].map(option => option.value));
  const chosenAnswer = modelNode.value, chosenPreparation = preparationModelNode.value;
  const selectedFolder = foldersNode.value;
  const response = await fetch("/api/options", {headers: {"Accept": "application/json"}});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Could not load document options.");
  if (request !== optionsRequest) return;
  medicalNoticeNode.textContent = data.medical_notice;
  medicalNoticeNode.dataset.model = data.medical_model;
  documentOptions = data.documents;
  modelSettings = data.model_settings;
  documentsNode.replaceChildren();
  modelNode.replaceChildren();
  preparationModelNode.replaceChildren();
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
    option.disabled = !(documentEntry.selectable ?? documentEntry.available);
    option.selected = selectedDocuments.has(documentEntry.id) && !option.disabled;
    documentsNode.append(option);
  }
  for (const model of data.models) {
    const option = document.createElement("option");
    option.value = model;
    option.textContent = model;
    option.title = data.model_descriptions[model];
    modelNode.append(option);
    if (model !== data.medical_model) preparationModelNode.append(option.cloneNode(true));
  }
  modelNode.value = modelSettingsDirty ? chosenAnswer : modelSettings.answer;
  preparationModelNode.value = modelSettingsDirty ? chosenPreparation : modelSettings.preparation;
  for (const folder of data.folders) {
    const option = document.createElement("option");
    option.value = folder;
    option.textContent = folder;
    foldersNode.append(option);
  }
  if (data.folders.includes(selectedFolder)) foldersNode.value = selectedFolder;
  updateDescription(modelNode, document.getElementById("model-description"));
  if (!optionsLoaded && !documentsNode.selectedOptions.length) {
    const ready = data.documents.filter(entry => ["ready", "ready_with_limitations"].includes(entry.processing.state)
      && entry.processing.text_ready).slice(0, 100);
    for (const option of documentsNode.options) option.selected = ready.some(entry => entry.id === option.value) && !option.disabled;
    if (!ready.length) {
      const first = [...documentsNode.options].find(option => !option.disabled && data.documents.some(entry =>
        entry.id === option.value && ["awaiting_processing", "update_pending"].includes(entry.processing.state)));
      if (first) first.selected = true;
    }
  }
  optionsLoaded = true;
  renderDocumentChoices();
  updateScope();
  medicalNoticeNode.hidden = actionNode.value === "visual_review"
    || modelSettings.answer !== medicalNoticeNode.dataset.model;
  renderProcessingStatus();
  await updateVisualPages();
}

async function manageFolders(action) {
  if (activeRequest) return false;
  const folder = action === "add_folder" ? folderPathNode.value : foldersNode.value;
  const file = filePathNode.value.trim();
  if ((action === "import_file" && !file)
      || (["add_folder", "remove_folder"].includes(action) && !folder)) {
    statusNode.textContent = action === "import_file" ? "Enter a local file path."
      : action === "add_folder" ? "Enter a local folder path." : "Select a saved folder.";
    return false;
  }
  const payload = {
    document_ids: [], action, model: modelNode.value, presentation: "prose", question: ""
  };
  if (["add_folder", "remove_folder"].includes(action)) payload.folder = folder;
  if (action === "import_file") payload.file = file;
  const request = {id: crypto.randomUUID(), cancelling: false, detached: false,
    isPicker: ["choose_folder", "choose_files"].includes(action)};
  startTracking(request);
  let responseReceived = false;
  let successful = false, chosenFolder = null;
  statusNode.textContent = request.isPicker
    ? "Choose or cancel in the macOS file or folder dialog." : "Working locally...";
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
    if (action === "choose_folder" && data.folder !== null) {
      folderPathNode.value = data.folder;
      chosenFolder = data.folder;
    }
    if (action === "add_folder") folderPathNode.value = "";
    if (action === "import_file") filePathNode.value = "";
    await loadOptions();
    if (action === "choose_files" && data.coverage.queued_documents.length) {
      for (const option of documentsNode.options) option.selected = data.coverage.queued_documents.includes(option.value);
      documentsNode.dispatchEvent(new Event("change"));
      renderDocumentChoices();
      if (!data.coverage.failed_documents) navigate("documents");
    }
    if (["refresh_folders", "qualify_vision"].includes(action) || data.coverage.failed_documents) {
      resultNode.replaceChildren();
      resultNode.dataset.domain = action === "qualify_vision" ? "settings" : "import";
      addText(resultNode, "h2", action === "qualify_vision" ? "Vision model qualification" : "File and folder report");
      addText(resultNode, "pre", data.formatted);
      if (data.warnings?.length) addText(resultNode, "p", data.warnings.join("\\n"), "warning");
      arrangeWorkspace(currentPage);
      if (resultNode.parentElement.parentElement.tagName === "DETAILS") resultNode.parentElement.parentElement.open = true;
    }
    statusNode.textContent = data.coverage.failed_refreshes
      ? "Folder refresh completed with errors. Review the results."
      : action === "add_folder" ? "Folder saved. Refresh folders to import its documents."
      : action === "remove_folder" ? "Folder removed; files and catalogue documents were not deleted."
      : action === "import_file" ? "File added. Open Preparation & activity to prepare it."
      : action === "qualify_vision" ? "Qualification finished. Review the model results."
      : action === "choose_files" ? data.formatted
      : action === "choose_folder" ? (data.folder === null
        ? "Folder selection cancelled." : "Adding your folder...")
      : "Folder refresh complete.";
    successful = !data.coverage.failed_refreshes && !data.coverage.failed_documents && !data.coverage.cancelled;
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
  if (successful && chosenFolder !== null) {
    if (!await manageFolders("add_folder")) return false;
    if (!await manageFolders("refresh_folders")) return false;
    navigate("documents");
    statusNode.textContent = "Folder added and checked. Choose the new files, then prepare them for questions.";
  }
  return successful;
}
addFolderButton.addEventListener("click", () => manageFolders("add_folder"));
browseFolderButton.addEventListener("click", () => manageFolders("choose_folder"));
removeFolderButton.addEventListener("click", () => manageFolders("remove_folder"));
refreshFoldersButton.addEventListener("click", () => manageFolders("refresh_folders"));
importFileButton.addEventListener("click", () => manageFolders("import_file"));
document.querySelector("#choose-files").addEventListener("click", () => manageFolders("choose_files"));
document.querySelector("#qualify-vision").addEventListener("click", () => manageFolders("qualify_vision"));
document.querySelector("#use-preparation-model").addEventListener("click", () => {
  if (activeRequest) return;
  preparationModelNode.value = "qwen3.5:4b";
  preparationModelNode.dispatchEvent(new Event("change"));
});
document.querySelector("#save-model-settings").addEventListener("click", async () => {
  if (activeRequest) return;
  const node = document.querySelector("#model-settings-status");
  const payload = {document_ids: [], action: "save_model_settings", model: modelNode.value,
    preparation_model: preparationModelNode.value, presentation: "prose", question: ""};
  const request = {id: crypto.randomUUID(), cancelling: false, detached: false};
  startTracking(request);
  node.textContent = "Saving local model defaults...";
  try {
    const response = await fetch("/api/query", {method: "POST",
      headers: {"Content-Type": "application/json", "Accept": "application/json",
        "X-Archive-It-Request": "1", "X-Archive-It-Request-Id": request.id},
      body: JSON.stringify(payload)});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not save model defaults.");
    modelSettingsDirty = false;
    await loadOptions();
    node.textContent = data.formatted;
    statusNode.textContent = "Model defaults saved.";
  } catch (error) {
    node.textContent = error instanceof Error ? error.message : "Could not confirm model defaults. Reload Settings to check.";
  } finally {
    finishTracking(request);
  }
});
document.querySelector("#check-models").addEventListener("click", async () => {
  const node = document.querySelector("#local-model-status");
  node.textContent = "Checking local model availability...";
  try {
    const response = await fetch("/api/models");
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not check local models.");
    node.textContent = data.roles.map(role => `${role.task}: ${role.model} (${role.status})`).join("; ");
  } catch (error) {
    node.textContent = error instanceof Error ? error.message : "Could not check local models.";
  }
});

cancelButton.addEventListener("click", async () => {
  const request = activeRequest;
  if (!request) return;
  cancelButton.disabled = true;
  request.cancelling = true;
  activityTitle.textContent = "Stopping request";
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
      activityTitle.textContent = "Working locally";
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
  const answerModel = modelNode.value, preparationModel = preparationModelNode.value;
  form.reset();
  modelNode.value = answerModel;
  preparationModelNode.value = preparationModel;
  folderPathNode.value = folderPath;
  foldersNode.value = folder;
  filePathNode.value = filePath;
  for (const option of documentsNode.options) option.selected = false;
  const first = [...documentsNode.options].find(option => !option.disabled);
  if (first) first.selected = true;
  pageDocument = null;
  pageEdit++;
  maxVisualPages = 0;
  pageCountNode.textContent = "";
  for (const page of Object.keys(pageActions)) selectedActions[page] = pageActions[page][0];
  navigate(currentPage, false);
  for (const select of [formatNode]) {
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
  const processSelected = !processAll && (event.submitter === processSelectedButton
    || (currentPage === "processing" && actionNode.value === "process_selected"));
  const payload = {
    document_ids: processAll ? [] : [...documentsNode.selectedOptions].map(option => option.value),
    action: processAll ? "process_all" : processSelected ? "process_selected" : document.querySelector("#action").value,
    model: "auto",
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
    payload.include_notes = document.querySelector("#include-notes").checked;
    payload.rebuild_index = document.querySelector("#rebuild-index").checked;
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
  resultNode.dataset.domain = ["index", "prepare", "process_all", "process_selected"].includes(payload.action)
    ? "processing" : "ask";
  arrangeWorkspace(currentPage);
  const request = {id: crypto.randomUUID(), cancelling: false, detached: false,
    isProcessing: processAll || processSelected};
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
    if (data.outcome === "needs_processing") {
      await loadOptions();
      renderQueryReadiness();
    }
    if (!response.ok) throw new Error(data.error || "The request failed.");
    const turn = document.createElement("article");
    turn.className = "turn";
    addText(turn, "h2", payload.question.trim() ||
      (payload.action === "process_all" ? "Process repository" :
       payload.action === "process_selected" ? "Process selected documents" :
       payload.action === "prepare" ? "Prepare notes" : "Index selected documents"));
    if (["index", "prepare", "process_all", "process_selected"].includes(payload.action)) {
      const count = data.coverage.failed_documents || 0;
      addText(turn, "p", count ? `${count} document(s) need attention. Review the saved status above.`
        : "Preparation finished. Your saved document statuses show what is ready.");
      const report = document.createElement("details");
      addText(report, "summary", "Technical report");
      addText(report, "pre", data.formatted);
      turn.append(report);
    } else if (payload.action === "search") {
      addText(turn, "p", data.evidence.length
        ? `Found ${data.evidence.length} source excerpts. These are passages from your documents, not a generated answer.`
        : "No matching passages found. Try different words or choose different documents.");
    } else addText(turn, "pre", payload.presentation === "prose" && typeof data.answer === "string"
      ? data.answer : data.formatted);
    if (data.coverage.medical_review) addText(turn, "p", medicalNoticeNode.textContent, "warning");
    if (data.warnings.length) {
      addText(turn, "p", data.warnings.join("\\n"), "warning");
    }
    if (data.evidence.length) {
      addText(turn, "h3", "Sources to check");
      if (data.source_links?.length) {
        for (const source of data.source_links) {
          const details = document.createElement("details");
          details.className = "source";
          details.open = payload.action === "search";
          addText(details, "summary", `[${source.label}] ${source.filename} · ${
            source.location.page ? `Page ${source.page}` : `Excerpt ${source.label}`}`);
          addText(details, "p", source.excerpt, "source-excerpt");
          if (documentOptions.some(entry => entry.id === source.document_id && entry.previewable)) {
            const button = addText(details, "button", `Open ${source.filename} · page ${source.page}`, "button source-button");
            button.type = "button";
            button.addEventListener("click", () => openOriginalSource(source.document_id, source.page, source.version_id));
          }
          turn.append(details);
        }
      } else for (const source of data.evidence) addText(turn, "p", source, "source");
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
        const trigger = document.createElement("button");
        trigger.type = "button"; trigger.className = "preview-trigger";
        trigger.setAttribute("aria-label", `Open original page ${preview.page}`);
        trigger.addEventListener("click", () => openOriginalSource(payload.document_ids[0], preview.page,
          data.coverage.document_versions?.[payload.document_ids[0]] ?? null));
        trigger.append(image);
        turn.append(trigger);
      }
    }
    addText(turn, "details", "");
    const details = turn.lastElementChild;
    addText(details, "summary", "Coverage details");
    addText(details, "p", `Action: ${payload.action} · Model routing: ${data.coverage.model || payload.model}`);
    addText(details, "pre", JSON.stringify(data.coverage, null, 2));
    resultNode.replaceChildren(turn);
    arrangeWorkspace(currentPage);
    if (["index", "prepare", "process_all", "process_selected"].includes(payload.action)) await loadOptions();
    statusNode.textContent = data.coverage.failed_documents || data.coverage.unavailable_documents
      || data.coverage.failed_refreshes
      ? "Completed with errors or unavailable documents. Review the per-document results."
      : request.isProcessing ? "Preparation complete. Ready documents can now be used for questions."
      : "Your answer is ready. Open its sources to check the details.";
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

navigate("overview", false);
const savedRequestId = sessionStorage.getItem(requestStorageKey);
if (savedRequestId) {
  startTracking({id: savedRequestId, cancelling: false, detached: true});
}
loadOptions().catch(error => {
  statusNode.textContent = error instanceof Error ? error.message : "Could not load options.";
  document.querySelector("#archive-summary-message").textContent = "Archive readiness unavailable. Reload the page to retry.";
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
        self.processing = ProcessingStore(library)
        self.processing.recover()
        with closing(self.library.connect()) as connection, connection:
            connection.execute("CREATE TABLE IF NOT EXISTS web_folders (path TEXT PRIMARY KEY)")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS web_model_settings "
                "(id INTEGER PRIMARY KEY CHECK(id=1), answer TEXT NOT NULL, preparation TEXT NOT NULL)"
            )
            connection.execute(
                "INSERT OR IGNORE INTO web_model_settings VALUES (1, ?, ?)", (CHAT_MODEL, REWRITE_MODEL),
            )

    def model_settings(self) -> dict[str, str]:
        with closing(self.library.connect()) as connection:
            row = connection.execute("SELECT answer, preparation FROM web_model_settings WHERE id=1").fetchone()
        assert row is not None
        return {"answer": row["answer"], "preparation": row["preparation"],
                "planning": REWRITE_MODEL, "embeddings": EMBEDDING_MODEL}

    def save_model_settings(self, answer: object, preparation: object) -> None:
        if answer not in MODELS or preparation not in (CHAT_MODEL, REWRITE_MODEL):
            raise DocumentQueryError("Choose a supported answer model and a non-medical preparation model.")
        with closing(self.library.connect()) as connection, connection:
            connection.execute(
                "UPDATE web_model_settings SET answer=?, preparation=? WHERE id=1", (answer, preparation),
            )
        self._session = None
        self._session_key = None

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
                    identifier, status = self.processing.queue(path)
                    results.append({"filename": path.name, "document_id": identifier, "status": status})
                except (DocumentQueryError, OSError) as error:
                    failed_documents.append(identifier)
                    if identifier in existing:
                        self.processing.state(identifier, "failed", "discovery", "Source cannot be queued.")
                    results.append({"filename": path.name, "document_id": identifier,
                                    "status": "failed", "error": str(error)})
            for identifier, entry in existing.items():
                source = Path(entry["source_path"])
                if (str(source.parent) == folder and identifier not in seen
                        and (selected is None or identifier in selected)
                        and source.name != ".DS_Store" and not source.name.startswith("._")):
                    failed_documents.append(identifier)
                    self.processing.state(identifier, "failed", "discovery", "Source file is missing.")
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
        readiness = self.processing.status(documents, index_profile(EMBEDDING_MODEL))
        return {
            entry["id"]: {
                "index_saved": entry["current_version"] in indexed,
                "note_models": notes.get(entry["current_version"], []),
                **readiness[entry["id"]],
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
                "previewable": entry["current_version"] is not None and (
                    Path(entry["source_path"]).suffix.casefold() in IMAGE_FORMATS
                    or Path(entry["source_path"]).suffix.casefold() == ".pdf"
                ),
                "selectable": entry["current_version"] is not None
                    or processing[entry["id"]]["state"] in ("awaiting_processing", "failed", "update_pending"),
                "quality": quality,
                "latest_attempt_status": entry["latest_attempt_status"],
                "latest_attempt_reason": entry["latest_attempt_reason"],
                "processing": processing[entry["id"]],
            })
        return {
            "documents": documents, "models": list(MODELS), "model_descriptions": MODEL_DESCRIPTIONS,
            "medical_model": MEDICAL_MODEL, "medical_notice": MEDICAL_NOTICE, "folders": self.folders(),
            "model_settings": self.model_settings(),
        }

    def installed_models(self) -> set[str]:
        client = Client(host=OLLAMA_BASE_URL, timeout=3, trust_env=False)
        try:
            return {entry.model for entry in client.list().models if entry.model}
        except (httpx.HTTPError, ConnectionError, ResponseError, TimeoutError) as error:
            raise DocumentQueryError("Cannot check installed models. Start the local Ollama service and retry.") from error
        finally:
            client.close()

    def require_models(self, models: list[str]) -> None:
        installed = self.installed_models()
        missing = []
        for model in dict.fromkeys(models):
            canonical = model if ":" in model.rsplit("/", 1)[-1] else model + ":latest"
            if not installed.intersection({model, canonical}):
                missing.append(model)
        if missing:
            raise DocumentQueryError(
                "Local AI setup needed. Missing models: " + ", ".join(missing)
                + ". Open Settings to check model defaults, install the missing models in Ollama, and retry. "
                "No substitute model was selected."
            )

    def local_models(self) -> dict:
        installed = self.installed_models()
        settings = self.model_settings()
        roles = []
        for task, model in [
            ("Question planning", REWRITE_MODEL),
            ("Reusable document notes", settings["preparation"]),
            ("Search embeddings", EMBEDDING_MODEL),
            ("Answers and synthesis", settings["answer"]),
            ("Medical extraction (explicit opt-in; clinician review)", MEDICAL_MODEL),
            *[("Vision candidate; requires qualification", model) for model in CANDIDATES],
        ]:
            canonical = model if ":" in model.rsplit("/", 1)[-1] else model + ":latest"
            roles.append({"task": task, "model": model,
                          "status": "installed" if installed.intersection({model, canonical}) else "not installed"})
        return {"roles": roles}

    def process_all(self, documents: list[dict], model: str, max_seconds: int, *,
                    log_prompts: bool, refresh: dict | None = None, include_notes: bool = True,
                    rebuild_index: bool = False, check_models: bool = False) -> dict:
        refresh = refresh or {"results": [], "failed_documents": [], "failed_folders": []}
        session = None
        if rebuild_index:
            self.processing.invalidate_indexes()
        results = []
        for position, entry in enumerate(documents, 1):
            check_cancelled()
            item = {
                "document_id": entry["id"], "filename": Path(entry["source_path"]).name,
                "version_id": entry["current_version"], "index": "skipped", "notes": "skipped",
                "extraction": "skipped", "previews": "not applicable",
                "extraction_quality": entry["quality"], "latest_attempt_status": entry["latest_attempt_status"],
            }
            if (entry["id"] in refresh["failed_documents"]
                    or str(Path(entry["source_path"]).parent) in refresh["failed_folders"]):
                item["error"] = "Source refresh failed; the previous version was not processed."
                results.append(item)
                continue
            callback = progress_callback.get()
            token = None
            if callback is not None:
                def update_progress(message: str, report: Callable[[str], None] = callback) -> None:
                    report(f"Document {position}/{len(documents)}: {message}")
                token = progress_callback.set(update_progress)
            stage = "extraction"
            try:
                self.processing.queue(Path(entry["source_path"]))
                self.processing.state(entry["id"], "processing", stage)
                report_progress("extracting text and OCR where needed")
                self.library.ingest(Path(entry["source_path"]), allow_visual_only=True)
                snapshot = self.library.snapshots([entry["id"]])[0]
                item["version_id"] = snapshot.version_id
                item["latest_attempt_status"] = snapshot.latest_attempt_status
                item["extraction"] = "reused" if snapshot.version_id == entry["current_version"] else "extracted"
                item["extraction_quality"] = {key: snapshot.extraction[key]
                                              for key in ("status", "issues", "ocr_used")}
                text_ready = any(segment["text"].strip() for segment in snapshot.extraction["segments"])
                visual_ready = False
                limitations = list(snapshot.extraction["issues"])
                if snapshot.extraction["status"] == "partial" and not limitations:
                    limitations.append("Extraction is partial.")
                stage = "index"
                self.processing.state(entry["id"], "processing", stage)
                report_progress("checking search index")
                if text_ready:
                    if check_models:
                        self.require_models([EMBEDDING_MODEL])
                    if session is None:
                        session = self.session_factory([entry["id"]], model)
                    if rebuild_index:
                        indexed = session.search.index([entry["id"]], rebuild=True)
                        rebuild_index = False
                    else:
                        indexed = session.search.index([entry["id"]])
                    item["index"] = "indexed" if indexed["indexed_versions"] else "reused"
                else:
                    item["index"] = "unavailable"
                    limitations.append("No indexable text. Text questions are unavailable; inspect the original or use visual review.")
                check_cancelled()
                stage = "previews"
                self.processing.state(entry["id"], "processing", stage)
                suffix = Path(entry["source_path"]).suffix.casefold()
                if suffix == ".pdf" or suffix in IMAGE_FORMATS:
                    version, suffix, data = stored_original(self.library, entry["id"])
                    if version != snapshot.version_id:
                        raise DocumentQueryError("Document version changed during processing. Rerun Processing.")
                    saved = self.processing.pages(version)
                    count = page_count(data, suffix)
                    self.processing.set_page_count(version, count)
                    for page in range(1, count + 1):
                        check_cancelled()
                        report_progress(f"preparing page image {page}/{count}")
                        if page not in saved:
                            self.processing.save_page(version, page, render_pages(data, suffix, [page])[0])
                    item["previews"] = "reused" if len(saved) == count else "prepared"
                    visual_ready = True
                if not text_ready and not visual_ready:
                    raise DocumentQueryError("No readable text or supported page images. Check the source file.")
                stage = "notes"
                self.processing.state(entry["id"], "processing", stage)
                if include_notes and text_ready:
                    assert session is not None
                    report_progress("checking prepared notes")
                    try:
                        if check_models:
                            self.require_models([model])
                        prepared = prepare_notes(self.library, session.search, session.model, [entry["id"]],
                                                 max_seconds=max_seconds, log_prompts=log_prompts)
                        if prepared["documents"][0]["version_id"] != snapshot.version_id:
                            raise DocumentQueryError("Document version changed during processing. Rerun Processing.")
                        item["notes"] = "reused" if prepared["documents"][0]["reused"] else "prepared"
                    except (DocumentQueryError, httpx.HTTPError, ConnectionError, ResponseError) as error:
                        item["notes"] = "failed"
                        item["error"] = str(error) if isinstance(error, DocumentQueryError) else (
                            "Local note-preparation model request failed."
                        )
                        limitations.append("Prepared notes unavailable: " + item["error"])
                        LOGGER.warning("Note preparation failed document=%s: %s", entry["id"], item["error"])
                current = self.library.snapshots([entry["id"]])[0]
                if current.version_id != snapshot.version_id:
                    stage = "index"
                    raise DocumentQueryError("Document version changed during processing. Rerun the batch.")
                check_cancelled()
                self.processing.publish(entry["id"], snapshot.version_id, index_profile(EMBEDDING_MODEL),
                                        model if item["notes"] in ("prepared", "reused") else None, limitations,
                                        text_ready=text_ready, visual_ready=visual_ready)
                item["state"] = "ready_with_limitations" if limitations else "ready"
            except RequestCancelled:
                self.processing.state(entry["id"], "awaiting_processing", stage,
                                      "Processing cancelled. Run Processing again to resume.")
                raise
            except (DocumentQueryError, ExtractionError) as error:
                item[stage] = "failed"
                item["error"] = str(error)
                self.processing.state(entry["id"], "failed", stage, str(error))
                LOGGER.warning("Bulk document processing failed stage=%s document=%s: %s",
                               stage, entry["id"], error)
            except (httpx.HTTPError, ConnectionError, ResponseError) as error:
                item[stage] = "failed"
                item["error"] = "Local model request failed. Check Ollama and the selected model."
                self.processing.state(entry["id"], "failed", stage, item["error"])
                LOGGER.warning("Bulk document processing failed stage=%s document=%s: %s",
                               stage, entry["id"], error)
            except (OSError, sqlite3.Error) as error:
                item[stage] = "failed"
                item["error"] = "Local storage or system error. Check application logs."
                self.processing.state(entry["id"], "failed", stage, item["error"])
                LOGGER.warning("Bulk document processing failed stage=%s document=%s: %s",
                               stage, entry["id"], error)
            finally:
                if token is not None:
                    progress_callback.reset(token)
            results.append(item)
        warnings = (["Prepared notes are experimental retrieval aids, not complete or verified facts."]
                    if include_notes else [])
        if not documents:
            warnings.append("No documents are in the catalogue. Import documents first.")
        return {
            "formatted": json.dumps({"refresh": refresh["results"], "documents": results},
                                    ensure_ascii=False, indent=2),
            "evidence": [],
            "coverage": {"failed_documents": sum("error" in item for item in results), "failed_refreshes": sum(
                item["status"] == "failed" for item in refresh["results"]),
                "unavailable_documents": sum(item["extraction"] == "failed" for item in results),
                         "exhaustive": False},
            "warnings": warnings,
        }

    def execute(self, payload: object) -> dict:
        versions = {}
        if (isinstance(payload, dict) and payload.get("action") in (
            "ask", "search", "summarize", "compare", "visual_review",
        ) and isinstance(payload.get("document_ids"), list)
                and all(isinstance(identifier, str) for identifier in payload["document_ids"])):
            selected = set(payload["document_ids"])
            versions = {entry["id"]: entry["current_version"] for entry in self.library.list_documents()
                        if entry["id"] in selected}
        result = self._execute(payload)
        if isinstance(payload, dict) and payload.get("model") == "auto":
            settings = self.model_settings()
            role = "preparation" if payload["action"] in (
                "prepare", "process_all", "process_selected", "index",
            ) else "answer"
            result["coverage"].setdefault(
                "model", EMBEDDING_MODEL if payload["action"] in ("search", "index") else settings[role],
            )
        if versions:
            current = {snapshot.document_id: snapshot.version_id for snapshot in self.library.snapshots(list(versions))}
            if current != versions:
                self._session = None
                self._session_key = None
                raise DocumentQueryError("Document versions changed during the query. No answer published; retry.")
            result["coverage"]["document_versions"] = versions
        return result

    def _execute(self, payload: object) -> dict:
        required_fields = {"document_ids", "action", "model", "presentation", "question"}
        if (not isinstance(payload, dict)
                or not required_fields <= payload.keys()
                or payload.keys() - required_fields - {
                    "log_prompts", "pages", "max_seconds", "fresh", "use_prepared_notes", "folder", "file",
                    "include_notes",
                    "rebuild_index",
                    "preparation_model",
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
        include_notes = payload.get("include_notes", True)
        rebuild_index = payload.get("rebuild_index", False)
        if action == "save_model_settings":
            if (document_ids != [] or question != "" or presentation != "prose"
                    or payload.keys() - required_fields - {"preparation_model"}):
                raise DocumentQueryError("Invalid model settings request.")
            self.save_model_settings(model, payload.get("preparation_model"))
            return {"formatted": "Model defaults saved. No models were downloaded.",
                    "evidence": [], "warnings": [], "coverage": {}}
        if "preparation_model" in payload:
            raise DocumentQueryError("Preparation model choices belong in Settings.")
        automatic = model == "auto"
        settings = self.model_settings()
        if automatic:
            model = settings["preparation"] if action in (
                "prepare", "process_all", "process_selected", "index",
            ) else settings["answer"]
        if "rebuild_index" in payload and (
            action not in ("process_all", "process_selected") or type(rebuild_index) is not bool
        ):
            raise DocumentQueryError("Index rebuild must be true or false for Processing.")
        if "include_notes" in payload and (
            action not in ("process_all", "process_selected") or type(include_notes) is not bool
        ):
            raise DocumentQueryError("Note preparation must be true or false for Processing.")
        if action == "choose_files":
            if document_ids != [] or "folder" in payload or "file" in payload:
                raise DocumentQueryError("Invalid file selection request.")
            report_progress("Choose or cancel in the macOS file dialog.")
            files = choose_local_files()
            if files is None:
                return {"formatted": "File selection cancelled.", "evidence": [], "warnings": [],
                        "coverage": {"queued_documents": [], "failed_documents": 0, "cancelled": True}}
            if len(files) > 100:
                raise DocumentQueryError("Choose at most 100 files at a time. No files were added.")
            queued = []
            failures = []
            for file in files:
                check_cancelled()
                try:
                    identifier, _ = self.processing.queue(Path(file))
                    queued.append(identifier)
                except (DocumentQueryError, OSError) as error:
                    failures.append(f"{Path(file).name}: {error}")
                    LOGGER.warning("File could not be queued: %s", error)
            return {"formatted": f"{len(queued)} file(s) added. Prepare them before asking questions.",
                    "evidence": [], "warnings": failures,
                    "coverage": {"queued_documents": queued, "failed_documents": len(failures)}}
        if action == "choose_folder":
            if document_ids or "folder" in payload or "file" in payload:
                raise DocumentQueryError("Invalid folder selection request.")
            report_progress("Choose or cancel in the macOS folder dialog.")
            folder = choose_local_folder()
            return {"folder": folder, "formatted": "", "evidence": [], "warnings": [], "coverage": {}}
        if action == "qualify_vision":
            if document_ids or "folder" in payload or "file" in payload:
                raise DocumentQueryError("Vision qualification does not take documents or paths.")
            report_progress("qualifying installed vision models on synthetic fixtures")
            result = qualify(self.library)
            return {"formatted": json.dumps(result, indent=2), "evidence": [],
                    "warnings": [] if result["selected_model"] else [
                        "No installed model passed vision qualification. Visual questions remain unavailable."
                    ], "coverage": {"qualified_model": result["selected_model"]}}
        if action == "import_file":
            file = payload.get("file")
            if (document_ids or "folder" in payload or not isinstance(file, str)
                    or not file.strip() or len(file) > 4096):
                raise DocumentQueryError("Enter an absolute local file path.")
            path = Path(file.strip()).expanduser()
            if not path.is_absolute():
                raise DocumentQueryError("Enter an absolute local file path.")
            identifier, status = self.processing.queue(path)
            return {"formatted": "File added. Open Preparation & activity to prepare it before asking questions.",
                    "evidence": [], "warnings": [], "coverage": {"queued_document": identifier, "status": status}}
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
        if (use_prepared or action == "prepare" or (
            action in ("process_all", "process_selected") and include_notes
        )) and model == MEDICAL_MODEL:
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
        if action == "visual_review" and len(document_ids) != 1:
            raise DocumentQueryError("Select exactly one document for visual review.")

        catalogue = self.library.list_documents()
        if action == "process_all":
            if "pages" in payload:
                raise DocumentQueryError("Page selection is only supported for visual review.")
            refresh = self.refresh_folders()
            catalogue = self.library.list_documents()
            return self.process_all(catalogue, model, max_seconds if max_seconds is not None else 600,
                                    log_prompts=log_prompts, refresh=refresh, include_notes=include_notes,
                                    rebuild_index=rebuild_index, check_models=automatic)
        selected_entries = {item["id"]: item for item in catalogue}
        if any(identifier not in selected_entries for identifier in document_ids):
            raise DocumentQueryError("A selected document does not exist. Reload the page and select again.")
        if action == "process_selected":
            if "pages" in payload:
                raise DocumentQueryError("Page selection is only supported for visual review.")
            refresh = self.refresh_folders(set(document_ids))
            selected_entries = {item["id"]: item for item in self.library.list_documents()}
            return self.process_all([selected_entries[identifier] for identifier in document_ids], model,
                                    max_seconds if max_seconds is not None else 600,
                                    log_prompts=log_prompts, refresh=refresh, include_notes=include_notes,
                                    rebuild_index=rebuild_index, check_models=automatic)
        if action not in ("index", "prepare"):
            self.processing.require_ready(
                [selected_entries[identifier] for identifier in document_ids], index_profile(EMBEDDING_MODEL),
                visual=action == "visual_review",
            )
        available = {item["id"]: item for item in catalogue if item["current_version"] is not None}
        if any(identifier not in available for identifier in document_ids):
            raise DocumentQueryError("A selected document is unavailable. Reload the page and select again.")
        if action == "visual_review":
            if presentation != "prose" or log_prompts:
                raise DocumentQueryError("Visual review uses prose and no prompt logging.")
            pages = payload.get("pages")
            if not isinstance(pages, list) or any(type(page) is not int for page in pages):
                raise DocumentQueryError("Select positive page numbers for visual review.")
            return visual_review(self.library, document_ids[0], question, pages, prepared_only=True)
        if "pages" in payload:
            raise DocumentQueryError("Page selection is only supported for visual review.")

        if automatic:
            required_models = [EMBEDDING_MODEL] if action in ("ask", "search", "index", "prepare") else []
            if action in ("ask", "summarize", "compare", "prepare"):
                required_models.append(model)
            if action == "ask":
                required_models.append(REWRITE_MODEL)
            if use_prepared:
                required_models.append(settings["preparation"])
            self.require_models(required_models)
        key = (tuple(document_ids), "auto:" + model if automatic else model)
        session = self._session
        new_session = False
        if session is None or key != self._session_key:
            session = self.session_factory(document_ids, model)
            self._session = session
            self._session_key = key
            new_session = True
        if automatic and use_prepared:
            session.prepared_note_model = get_llm(settings["preparation"])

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
        source_links = []
        from document_search import source_label
        for record in result.evidence:
            evidence_sources.append(source_label(record))
            source_links.append({
                "label": record["label"], "document_id": record["document_id"],
                "version_id": record["version_id"], "filename": Path(record["source_path"]).name,
                "location": record["location"], "page": record["location"].get("page", 1),
                "excerpt": record["text"],
            })
        return {
            "formatted": render_answer(result, presentation),
            "answer": result.answer,
            "evidence": evidence_sources,
            "source_links": source_links,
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
        self.active_progress_history: deque[str] = deque(maxlen=20)
        self.active_started = 0.0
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
        elif self.path == "/api/models":
            try:
                self._send_json(200, self.server.app.local_models())
            except DocumentQueryError as error:
                self._send_json(502, {"error": str(error)})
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
                    history = list(self.server.active_progress_history)
                    elapsed = max(0, int(monotonic() - self.server.active_started))
                self._send_json(200, {"progress": progress, "history": history, "elapsed_seconds": elapsed})
            except ValueError:
                self._send_json(400, {"error": "Invalid progress request."})
        elif parsed.path == "/api/visual-pages":
            try:
                params = parse_qs(parsed.query, keep_blank_values=True, max_num_fields=1)
                if set(params) != {"document_id"} or len(params["document_id"]) != 1 or not params["document_id"][0]:
                    raise DocumentQueryError("Select exactly one document for visual review.")
                version_id, suffix, data = stored_original(self.server.app.library, params["document_id"][0])
                saved_count = self.server.app.processing.page_count(version_id)
                self._send_json(200, {"page_count": saved_count if saved_count is not None else page_count(data, suffix),
                                      "max_pages": MAX_VISION_PAGES, "version_id": version_id})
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
                page = int(params["page"][0])
                image = self.server.app.processing.page(version, page) if page in (
                    self.server.app.processing.pages(version)
                ) else render_pages(data, suffix, [page])[0]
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
                self.server.active_progress_history.clear()
                self.server.active_progress_history.append(self.server.active_progress)
                self.server.active_started = monotonic()
            token = request_cancellation.set(cancellation)
            def update_progress(message: str) -> None:
                with self.server.request_lock:
                    self.server.active_progress = message
                    if not self.server.active_progress_history or self.server.active_progress_history[-1] != message:
                        self.server.active_progress_history.append(message)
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
        except DocumentsNotReady as error:
            LOGGER.info("Browser query blocked by document readiness documents=%d", len(error.documents))
            self._send_json(409, {"error": str(error), "outcome": "needs_processing",
                                  "documents": error.documents, "next_action": "processing"})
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
