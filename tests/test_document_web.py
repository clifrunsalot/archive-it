import asyncio
import http.client
import json
import shutil
import socket
import subprocess
import threading
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from PIL import Image

import document_library
import document_vision
import document_vision_benchmark
import document_web
from document_cancellation import check_cancelled
from document_progress import report_progress
from document_library import DocumentLibrary, DocumentQueryError, Extraction
from document_search import AnswerResult, index_profile, source_label
from document_web import PAGE, DocumentWebApp, LocalHTTPServer, RequestHandler, serve
from medical_model import MEDICAL_MODEL, MEDICAL_NOTICE


class FakeSession:
    def __init__(self):
        self.search = Mock()
        self.model = object()
        self.previous_result = None
        self.log_prompt_values = []
        self.search.index.return_value = {"indexed": 1}
        self.search.search.return_value = {"passages": [], "coverage": {"exhaustive": False}}

    def execute(self, question, presentation, *, log_prompts=False, use_prepared_notes=False):
        self.log_prompt_values.append(log_prompts)
        self.previous_result = AnswerResult(
            f"Answer to: {question}", [], {
                "exhaustive": False, "prepared_notes_used": use_prepared_notes,
            },
        )
        return self.previous_result.prose()


@pytest.fixture
def web_context(tmp_path):
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("First document.")
    second.write_text("Second document.")
    identifiers = [library.ingest(first), library.ingest(second)]
    sessions = []

    def create_session(document_ids, model):
        session = FakeSession()
        sessions.append((document_ids, model, session))
        return session

    app = DocumentWebApp(library, create_session)
    for snapshot in library.snapshots():
        app.processing.publish(snapshot.document_id, snapshot.version_id,
                               index_profile(document_web.EMBEDDING_MODEL), None, [])
    return library, identifiers, app, sessions


def request_payload(identifiers, **changes):
    payload = {
        "document_ids": identifiers[:1],
        "action": "ask",
        "model": "deepseek-r1:8b",
        "presentation": "prose",
        "question": "What is stated?",
    }
    payload.update(changes)
    return payload


def test_options_only_expose_filenames_not_full_source_paths(web_context):
    _, identifiers, app, _ = web_context

    options = app.options()

    assert [document["id"] for document in options["documents"]] == identifiers
    assert [document["filename"] for document in options["documents"]] == [
        "first.txt", "second.txt",
    ]
    assert all("source_path" not in document for document in options["documents"])
    assert "deepseek-r1:8b" in options["models"]
    assert MEDICAL_MODEL in options["models"]
    assert options["medical_notice"] == MEDICAL_NOTICE
    assert options["medical_model"] == MEDICAL_MODEL


def test_dropdown_choices_have_purpose_descriptions(web_context):
    class DropdownParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.select = None
            self.choices = {"action": {}, "format": {}}

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == "select":
                self.select = attrs.get("id")
            elif tag == "option" and self.select in self.choices:
                self.choices[self.select][attrs["value"]] = attrs.get("title", "")

        def handle_endtag(self, tag):
            if tag == "select":
                self.select = None

    parser = DropdownParser()
    parser.feed(PAGE)
    assert set(parser.choices["action"]) == {
        "ask", "search", "summarize", "compare", "process_selected", "index", "prepare", "visual_review",
    }
    assert set(parser.choices["format"]) == {"prose", "list", "ascii_table", "csv"}
    assert all(text for options in parser.choices.values() for text in options.values())

    options = web_context[2].options()
    assert set(options["model_descriptions"]) == set(options["models"])
    assert all(options["model_descriptions"].values())
    assert "clinician review" in options["model_descriptions"][MEDICAL_MODEL]


def test_reset_button_does_not_shadow_form_reset():
    assert 'id="reset-fields"' in PAGE
    assert 'id="reset"' not in PAGE


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed for browser JavaScript tests")
def test_reset_preserves_model_choices_in_settings():
    script = r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
const page = require("node:fs").readFileSync(0, "utf8");
const reset = page.slice(page.indexOf('resetButton.addEventListener("click"'),
                         page.indexOf('form.addEventListener("submit"'));
const modelNode = {value: "qwen3.5:4b"}, preparationModelNode = {value: "deepseek-r1:8b"};
let click;
const context = vm.createContext({
  resetButton: {addEventListener(_, callback) { click = callback; }},
  activeRequest: null, modelNode, preparationModelNode,
  folderPathNode: {value: ""}, foldersNode: {value: ""}, filePathNode: {value: ""},
  form: {reset() { modelNode.value = "deepseek-r1:8b"; preparationModelNode.value = "qwen3.5:4b"; }},
  documentsNode: {options: []}, pageDocument: null, pageEdit: 0, maxVisualPages: 0,
  pageCountNode: {}, pageActions: {ask: ["ask"]}, selectedActions: {}, currentPage: "ask",
  navigate() {}, formatNode: {dispatchEvent() {}}, Event, updateScope() {}, statusNode: {},
});
vm.runInContext(reset, context);
click();
assert.equal(modelNode.value, "qwen3.5:4b");
assert.equal(preparationModelNode.value, "deepseek-r1:8b");
"""
    result = subprocess.run(["node", "-e", script], input=PAGE, capture_output=True,
                            text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_shared_query_controls_move_together_between_workspaces():
    class AncestorParser(HTMLParser):
        void_tags = {"area", "base", "br", "col", "embed", "hr", "img", "input",
                     "link", "meta", "param", "source", "track", "wbr"}

        def __init__(self):
            super().__init__()
            self.stack = []
            self.ancestors = {}

        def handle_starttag(self, tag, attrs):
            identifier = dict(attrs).get("id")
            if identifier:
                self.ancestors[identifier] = [item[1] for item in self.stack]
            if tag not in self.void_tags:
                self.stack.append((tag, identifier))

        def handle_endtag(self, tag):
            if self.stack and self.stack[-1][0] == tag:
                self.stack.pop()

    parser = AncestorParser()
    parser.feed(PAGE)
    for identifier in ("action", "format", "pages", "question", "submit",
                       "reset-fields", "process-all", "process-selected"):
        assert "shared-controls" in parser.ancestors[identifier]
        assert "query-form" in parser.ancestors[identifier]
    assert "shared-controls" not in parser.ancestors["selected-list"]
    for identifier in ("model", "preparation-model"):
        assert "shared-controls" not in parser.ancestors[identifier]
        assert "query-form" in parser.ancestors[identifier]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed for browser JavaScript tests")
def test_navigation_preserves_scope_and_per_workspace_action():
    script = r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
const page = require("node:fs").readFileSync(0, "utf8");
const navigation = page.slice(page.indexOf("const pageActions ="),
                              page.indexOf("function addText("));
const pages = ["overview", "documents", "import", "processing", "ask", "synthesis", "visual", "settings"];
const views = pages.map(name => ({dataset: {view: name}, hidden: false}));
const buttons = pages.map(name => ({
  dataset: {page: name}, attributes: {},
  setAttribute(key, value) { this.attributes[key] = value; },
  removeAttribute(key) { delete this.attributes[key]; },
  addEventListener() {},
}));
const slots = Object.fromEntries(pages.map(name => [name, {
  append(node) { this.child = node; },
}]));
const labels = Object.fromEntries(["breadcrumb", "action-label", "model-label", "batch-controls"]
  .map(name => [name, {}]));
labels["selected-list"] = {replaceChildren() {}};
const summaries = [{}, {}];
const checkboxes = [{value: "one"}, {value: "two"}];
const handlers = {};
const actionNode = {
  value: "ask", options: ["ask", "search", "summarize", "compare", "process_selected", "index", "prepare", "visual_review"]
    .map(value => ({value})),
  addEventListener(name, callback) { handlers[name] = callback; },
  dispatchEvent(event) { handlers[event.type]?.(); },
};
const documentsNode = {
  selectedOptions: [{value: "one"}, {value: "two"}],
  addEventListener() {},
};
const document = {
  querySelectorAll(selector) {
    return {
      "[data-view]": views, "[data-page]": buttons, "[data-go]": [],
      ".scope-summary": summaries, "#document-choices input": checkboxes,
    }[selector];
  },
  querySelector(selector) {
    if (selector.startsWith("#")) return labels[selector.slice(1)];
    const slot = selector.match(/^\[data-controls-slot="([^"]+)"\]$/);
    if (slot) return slots[slot[1]];
    if (selector.endsWith(" h1")) return {focus() {}};
    throw Error(`Unexpected selector ${selector}`);
  },
};
const context = vm.createContext({
  document, actionNode, documentsNode, Event,
  addText() {},
  documentOptions: [{id: "one", filename: "first.txt"}, {id: "two", filename: "second.txt"}],
  sharedControls: {question: "Keep this question"},
  arrangeWorkspace() {},
  sidebar: {classList: {remove() {}}},
  menuButton: {setAttribute() {}, addEventListener() {}},
});
vm.runInContext(navigation + `
  updateScope();
  navigate("processing", false);
  actionNode.value = "prepare";
  actionNode.dispatchEvent(new Event("change"));
  navigate("ask", false);
  actionNode.value = "search";
  actionNode.dispatchEvent(new Event("change"));
  navigate("documents", false);
  navigate("processing", false);
`, context);
assert.equal(actionNode.value, "prepare");
assert.equal(slots.processing.child.question, "Keep this question");
assert.equal(summaries[0].textContent, "2 selected: first.txt, second.txt");
assert.equal(checkboxes[0].checked, true);
assert.equal(checkboxes[1].checked, true);
assert.equal(views.find(view => view.dataset.view === "processing").hidden, false);
assert.equal(buttons.find(button => button.dataset.page === "processing").attributes["aria-current"], "page");
assert.deepEqual(actionNode.options.filter(option => !option.disabled).map(option => option.value), ["process_selected", "index", "prepare"]);
vm.runInContext('navigate("ask", false)', context);
assert.equal(actionNode.value, "search");
assert.equal(slots.ask.child, slots.processing.child);
vm.runInContext('navigate("settings", false)', context);
assert.equal(slots.ask.child, slots.processing.child);
assert.equal(labels.breadcrumb.textContent, "Setup / Settings");
assert.equal(views.find(view => view.dataset.view === "settings").hidden, false);
vm.runInContext('navigate("overview", false)', context);
assert.equal(labels.breadcrumb.textContent, "Overview");
assert.equal(slots.ask.child, slots.processing.child);
"""
    node = shutil.which("node")
    assert node is not None
    result = subprocess.run(
        [node, "-e", script], input=PAGE, capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed for browser JavaScript tests")
def test_bulk_document_selection_skips_unavailable_and_notifies_listeners():
    script = r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
const page = require("node:fs").readFileSync(0, "utf8");
const selection = page.slice(page.indexOf("function setAllDocumentsSelected("),
                             page.indexOf("function renderProcessingStatus("));
const controls = {};
const options = [
  {value: "one", selected: true, disabled: false},
  {value: "two", selected: false, disabled: false},
  {value: "unavailable", selected: false, disabled: true},
];
let updates = [];
const documentsNode = {
  options,
  dispatchEvent(event) {
    assert.equal(event.type, "change");
    updates.push(this.options.filter(option => option.selected).map(option => option.value));
  },
};
const document = {
  querySelector(selector) {
    return {addEventListener: (_, callback) => { controls[selector] = callback; }};
  },
};
vm.runInNewContext(selection, {document, documentsNode, Event});
controls["#select-all"]();
assert.deepEqual(updates.at(-1), ["one", "two"]);
assert.equal(options[2].selected, false);
controls["#deselect-all"]();
assert.deepEqual(updates.at(-1), []);
controls["#select-all"]();
assert.deepEqual(updates.at(-1), ["one", "two"]);
options.length = 0;
controls["#deselect-all"]();
controls["#select-all"]();
assert.deepEqual(updates.at(-1), []);
assert.equal(updates.length, 5);
"""
    node = shutil.which("node")
    assert node is not None
    result = subprocess.run(
        [node, "-e", script], input=PAGE, capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed for browser JavaScript tests")
def test_archive_summary_and_document_badges_show_readiness_without_reprocessing():
    script = r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
const html = require("node:fs").readFileSync(0, "utf8");
class Element {
  constructor(tag) { this.tag = tag; this.children = []; this.textContent = ""; this.attributes = {}; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  setAttribute(name, value) { this.attributes[name] = value; }
  addEventListener() {}
}
function text(element) { return [element.textContent, ...element.children.map(text)].join(" "); }
const nodes = {};
nodes["#document-search"] = {value: ""};
nodes["#document-filter"] = {value: "all"};
const document = {
  createElement: tag => new Element(tag),
  querySelector: selector => nodes[selector] ||= new Element("div")
};
const states = ["ready", "ready_with_limitations", "processing", "awaiting_processing", "update_pending", "failed", "unknown"];
const entries = states.map((state, index) => ({
  id: String(index), filename: `document-${index}.pdf`, selectable: true, available: true,
  processing: {state, stage: "index", text_ready: index === 0, visual_ready: index <= 1,
    completed_at: index === 0 ? "2026-12-10T12:00:00Z" : null,
    limitations: index === 1 ? ["OCR requires review"] : [], error: index === 5 ? "Source missing" : null}
}));
const context = vm.createContext({
  document, documentOptions: entries,
  documentsNode: {selectedOptions: [{value: "0"}], options: []}
});
vm.runInContext(html.slice(html.indexOf("function addText("), html.indexOf("function arrangeWorkspace("))
  + html.slice(html.indexOf("function documentStatus("), html.indexOf('document.querySelector("#document-search").addEventListener')), context);
vm.runInContext("renderArchiveSummary(); renderDocumentChoices()", context);
assert.match(nodes["#archive-summary-message"].textContent, /2 of 7 documents/);
assert.match(nodes["#archive-capabilities"].textContent, /Text-query ready: 1 · Visual pages ready: 2/);
assert.match(nodes["#archive-completed"].textContent, /Latest successful document processing/);
assert.match(nodes["#archive-completed"].textContent, /1 prepared document\(s\) have no recorded/);
assert.deepEqual(nodes["#archive-counts"].children.map(card => card.children[0].textContent), ["1", "1", "1", "3", "1"]);
const choices = nodes["#document-choices"].children;
assert.equal(choices[0].children[0].checked, true);
assert.equal(choices[1].children[0].checked, false);
assert.match(text(choices[1]), /⚠ Ready with limitations/);
assert.match(text(choices[1]), /Visual pages ready/);
assert.doesNotMatch(text(choices[1]), /Text-query ready/);
assert.match(text(choices[1]), /Completion time not recorded/);
assert.match(text(choices[2]), /↻ Getting ready.*Current step: index/);
assert.match(text(choices[3]), /⏳ Waiting to prepare/);
assert.match(text(choices[4]), /↻ Update found/);
assert.match(text(choices[5]), /✕ Couldn't prepare.*Source missing/);
assert.match(text(choices[6]), /Status unavailable/);
const badge = choices[0].children[2].children[1];
assert.equal(badge.children[0].attributes["aria-hidden"], "true");
assert.equal(badge.children[1].textContent, "Ready");
entries[2].processing.state = "ready";
entries[2].processing.text_ready = true;
vm.runInContext("renderArchiveSummary()", context);
assert.match(nodes["#archive-summary-message"].textContent, /3 of 7/);
entries.length = 0;
vm.runInContext("renderArchiveSummary()", context);
assert.match(nodes["#archive-summary-message"].textContent, /No documents/);
assert.match(nodes["#archive-completed"].textContent, /No successful processing completion/);
entries.push(...states.map((state, index) => ({id:String(index),filename:`document-${index}.pdf`,
  processing:{state, limitations:[]}, available:true})));
nodes["#document-search"].value = "document-1";
vm.runInContext("renderDocumentChoices()", context);
assert.equal(nodes["#document-choices"].children.length, 1);
assert.match(text(nodes["#document-choices"].children[0]), /document-1/);
nodes["#document-search"].value = "";
nodes["#document-filter"].value = "ready";
vm.runInContext("renderDocumentChoices()", context);
assert.equal(nodes["#document-choices"].children.length, 2);
"""
    result = subprocess.run([shutil.which("node"), "-e", script], input=PAGE,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_medical_model_selection_reaches_session_factory(web_context):
    _, identifiers, app, sessions = web_context
    app.execute(request_payload(identifiers, model=MEDICAL_MODEL))
    assert sessions[0][1] == MEDICAL_MODEL


def test_browser_server_rejects_invalid_port(web_context):
    library, _, _, _ = web_context
    with pytest.raises(DocumentQueryError, match="Port must be between"):
        serve(library, 0)


def test_execute_reuses_session_for_varied_questions_and_rebuilds_on_scope_change(web_context):
    _, identifiers, app, sessions = web_context
    first = request_payload(identifiers)
    second = request_payload(identifiers, question="What else?")

    assert "Answer to: What is stated?" in app.execute(first)["formatted"]
    assert "Answer to: What else?" in app.execute(second)["formatted"]
    assert sessions[0][2].log_prompt_values == [False, False]
    assert "Answer to: Logged question" in app.execute(request_payload(
        identifiers, question="Logged question", log_prompts=True,
    ))["formatted"]
    assert sessions[0][2].log_prompt_values == [False, False, True]
    assert len(sessions) == 1
    assert "Answer to: New scope" in app.execute(request_payload(
        identifiers, document_ids=identifiers[1:], question="New scope",
    ))["formatted"]
    assert len(sessions) == 2


@pytest.mark.parametrize("changes", [
    {"document_ids": []},
    {"action": "unknown"},
    {"model": "remote-model"},
    {"question": ""},
    {"action": "compare", "document_ids": ["one"]},
    {"log_prompts": "true"},
])
def test_execute_rejects_invalid_action_parameters(web_context, changes):
    _, identifiers, app, _ = web_context
    with pytest.raises(DocumentQueryError):
        app.execute(request_payload(identifiers, **changes))


def test_index_action_uses_existing_search_index_service(web_context):
    _, identifiers, app, sessions = web_context

    result = app.execute(request_payload(
        identifiers, action="index", question="",
    ))

    assert json.loads(result["formatted"]) == {"indexed": 1}
    sessions[0][2].search.index.assert_called_once_with(identifiers[:1])


def test_prepare_action_and_opt_in_answer_are_explicit(web_context, monkeypatch):
    _, identifiers, app, sessions = web_context
    prepare = Mock(return_value={"documents": [], "exhaustive": False})
    monkeypatch.setattr("document_web.prepare_notes", prepare)
    result = app.execute(request_payload(
        identifiers, action="prepare", question="", max_seconds=120,
    ))
    prepare.assert_called_once_with(
        app.library, sessions[0][2].search, sessions[0][2].model, identifiers[:1],
        max_seconds=120, log_prompts=False,
    )
    assert "experimental" in result["warnings"][0]
    answer = app.execute(request_payload(identifiers, use_prepared_notes=True))
    assert answer["coverage"]["prepared_notes_used"]
    assert "non-exhaustive" in answer["warnings"][0]


def test_folder_refresh_tracks_new_changed_missing_and_failed_sources(web_context, tmp_path):
    library, identifiers, app, _ = web_context
    folder = tmp_path / "folder"
    folder.mkdir()
    source = folder / "new.txt"
    source.write_text("Original.")
    (folder / ".DS_Store").write_text("metadata")
    nested = folder / "nested"
    nested.mkdir()
    (nested / "ignored.txt").write_text("Ignored.")

    app.execute(request_payload([], action="add_folder", folder=str(folder), question=""))
    assert DocumentWebApp(library).folders() == [str(folder)]
    refresh = app.execute(request_payload([], action="refresh_folders", question=""))
    first = json.loads(refresh["formatted"])
    assert [(item["filename"], item["status"]) for item in first] == [("new.txt", "new")]
    identifier = first[0]["document_id"]
    assert next(item for item in library.list_documents() if item["id"] == identifier)["current_version"] is None
    library.ingest(source)
    original_version = library.snapshots([identifier])[0].version_id

    refresh = app.execute(request_payload([], action="refresh_folders", question=""))
    assert json.loads(refresh["formatted"])[0]["status"] == "unchanged"
    source.write_text("Revised.")
    refresh = app.execute(request_payload([], action="refresh_folders", question=""))
    assert json.loads(refresh["formatted"])[0]["status"] == "updated"
    assert library.snapshots([identifier])[0].version_id == original_version
    library.ingest(source)
    assert library.snapshots([identifier])[0].version_id != original_version
    source.write_text("Original.")
    refresh = app.execute(request_payload([], action="refresh_folders", question=""))
    assert json.loads(refresh["formatted"])[0]["status"] == "updated"
    library.ingest(source)
    assert library.snapshots([identifier])[0].version_id == original_version

    source.write_bytes(b"\xff")
    refresh = app.execute(request_payload([], action="refresh_folders", question=""))
    assert json.loads(refresh["formatted"])[0]["status"] == "updated"
    assert refresh["coverage"]["failed_refreshes"] == 0
    source.unlink()
    refresh = app.execute(request_payload([], action="refresh_folders", question=""))
    assert json.loads(refresh["formatted"])[0]["error"] == "Source file is missing."
    assert library.snapshots([identifier])[0].version_id == original_version
    app.execute(request_payload([], action="remove_folder", folder=str(folder), question=""))
    assert app.folders() == []
    assert len(library.list_documents()) == len(identifiers) + 1


def test_folder_chooser_returns_selection_without_saving(web_context, tmp_path, monkeypatch):
    _, _, app, _ = web_context
    folder = tmp_path / "Folder with spaces "
    folder.mkdir()
    monkeypatch.setattr(document_web.sys, "platform", "darwin")
    run = Mock(return_value=subprocess.CompletedProcess([], 0, stdout=f"{folder}/\n", stderr=""))
    monkeypatch.setattr(document_web.subprocess, "run", run)

    result = app.execute(request_payload([], action="choose_folder", question=""))
    assert result["folder"] == f"{folder}/"
    assert app.folders() == []
    run.assert_called_once_with(
        ["/usr/bin/osascript", "-e", document_web.FOLDER_DIALOG_SCRIPT],
        capture_output=True, text=True, timeout=600, check=False,
    )
    app.execute(request_payload([], action="add_folder", folder=result["folder"], question=""))
    assert app.folders() == [str(folder)]


def test_folder_chooser_cancel_and_failures_are_explicit(web_context, monkeypatch):
    _, _, app, _ = web_context
    monkeypatch.setattr(document_web.sys, "platform", "darwin")
    run = Mock(return_value=subprocess.CompletedProcess([], 0, stdout="\n", stderr=""))
    monkeypatch.setattr(document_web.subprocess, "run", run)
    assert app.execute(request_payload([], action="choose_folder", question=""))["folder"] is None
    run.return_value = subprocess.CompletedProcess([], 1, stdout="", stderr="private system details")
    with pytest.raises(DocumentQueryError, match="Automation permissions"):
        app.execute(request_payload([], action="choose_folder", question=""))
    run.side_effect = subprocess.TimeoutExpired("osascript", 600)
    with pytest.raises(DocumentQueryError, match="timed out"):
        app.execute(request_payload([], action="choose_folder", question=""))


def test_native_file_selection_queues_without_parsing_and_reports_partial_failure(
    web_context, tmp_path, monkeypatch,
):
    library, _, app, sessions = web_context
    source = tmp_path / "Notes with spaces\nand a newline.txt"
    source.write_text("Do not parse during addition.")
    missing = tmp_path / "missing.txt"
    monkeypatch.setattr(document_web.sys, "platform", "darwin")
    run = Mock(return_value=subprocess.CompletedProcess(
        [], 0, stdout=f"{source}\0{missing}\n", stderr="",
    ))
    monkeypatch.setattr(document_web.subprocess, "run", run)
    ingest = Mock(side_effect=AssertionError("Addition must not parse documents."))
    monkeypatch.setattr(library, "ingest", ingest)

    result = app.execute(request_payload([], action="choose_files", question=""))

    assert len(result["coverage"]["queued_documents"]) == 1
    assert result["coverage"]["failed_documents"] == 1
    assert "missing.txt" in result["warnings"][0]
    entry = next(item for item in app.options()["documents"] if item["filename"] == source.name)
    assert entry["processing"]["state"] == "awaiting_processing"
    assert next(item for item in library.list_documents() if item["id"] == entry["id"])["current_version"] is None
    assert sessions == []
    ingest.assert_not_called()
    run.assert_called_once_with(
        ["/usr/bin/osascript", "-e", document_web.FILE_DIALOG_SCRIPT],
        capture_output=True, text=True, timeout=600, check=False,
    )


def test_native_file_selection_cancellation_and_limit_do_not_queue(web_context, monkeypatch):
    _, _, app, _ = web_context
    choose = Mock(return_value=None)
    monkeypatch.setattr(document_web, "choose_local_files", choose)
    queue = Mock(side_effect=AssertionError("No files should be queued."))
    monkeypatch.setattr(app.processing, "queue", queue)
    result = app.execute(request_payload([], action="choose_files", question=""))
    assert result["coverage"]["cancelled"] is True
    assert result["coverage"]["queued_documents"] == []
    choose.return_value = ["/example.txt"] * 101
    with pytest.raises(DocumentQueryError, match="at most 100"):
        app.execute(request_payload([], action="choose_files", question=""))
    queue.assert_not_called()


def test_search_exposes_structured_sources_and_preserves_evidence(web_context):
    library, identifiers, app, _ = web_context
    snapshot = library.snapshots(identifiers[:1])[0]
    record = {
        "label": 1, "document_id": snapshot.document_id, "version_id": snapshot.version_id,
        "source_path": str(snapshot.source_path), "segment": 1, "location": {"page": 2},
        "quality": {"status": "complete", "issues": []}, "latest_attempt_status": "extracted",
        "text": "First document.",
    }
    session = FakeSession()
    session.search.search.return_value = {"passages": [record], "coverage": {"exhaustive": False}}
    app.session_factory = lambda document_ids, model: session

    result = app.execute(request_payload(identifiers, action="search"))

    assert result["source_links"] == [{
        "label": 1, "document_id": snapshot.document_id, "version_id": snapshot.version_id,
        "filename": "first.txt", "location": {"page": 2}, "page": 2, "excerpt": "First document.",
    }]
    assert result["evidence"] == [source_label(record)]
    assert result["answer"] == "Retrieved passages (search output, not a generated answer)."


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed for browser JavaScript tests")
def test_scope_bulk_selection_is_staged_and_skips_disabled_documents():
    script = r"""
const assert = require("node:assert/strict"), vm = require("node:vm");
const html = require("node:fs").readFileSync(0, "utf8");
const inputs = [
  {value:"ready", checked:true, disabled:false},
  {value:"waiting", checked:false, disabled:false},
  {value:"unavailable", checked:false, disabled:true},
];
const nodes = {};
const options = inputs.map(input => ({value:input.value, selected:input.checked}));
let changes = 0, closed = false;
const context = vm.createContext({
  document: {
    querySelector: key => nodes[key] ??= {
      addEventListener(_, callback){this.click=callback;}, close(){closed=true;},
    },
    querySelectorAll: key => key.endsWith(":checked") ? inputs.filter(input=>input.checked) : inputs,
  },
  documentsNode:{options, dispatchEvent(){changes++;}},
  resultNode:{replaceChildren(){}}, activeRequest:null, statusNode:{textContent:""},
  Event:class {},
});
vm.runInContext(html.slice(html.indexOf('document.querySelector("#scope-select-all").addEventListener'),
  html.indexOf('document.querySelector("#scope-ready").addEventListener')), context);
nodes["#scope-select-all"].click();
assert.deepEqual(inputs.map(input=>input.checked), [true,true,false]);
assert.deepEqual(options.map(option=>option.selected), [true,false,false]);
assert.equal(changes, 0);
nodes["#scope-apply"].click();
assert.deepEqual(options.map(option=>option.selected), [true,true,false]);
assert.equal(changes, 1);
assert.equal(closed, true);
inputs[2].checked = true;
nodes["#scope-deselect-all"].click();
assert.ok(inputs.every(input=>!input.checked));
assert.deepEqual(options.map(option=>option.selected), [true,true,false]);
nodes["#scope-apply"].click();
assert.ok(options.every(option=>!option.selected));
"""
    result = subprocess.run(
        [shutil.which("node"), "-e", script], input=PAGE, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed for browser JavaScript tests")
def test_query_readiness_blocks_unprepared_oversized_and_busy_scope():
    script = r"""
const assert = require("node:assert/strict"), vm = require("node:vm");
const html = require("node:fs").readFileSync(0, "utf8");
const nodes = {};
const context = vm.createContext({
  document: {querySelector: key => nodes[key] ??= {hidden:false, textContent:""}},
  documentsNode: {selectedOptions: [{value:"1"}, {value:"2"}]},
  documentOptions: [
    {id:"1", filename:"Ready.txt", processing:{state:"ready", text_ready:true}},
    {id:"2", filename:"Waiting.txt", processing:{state:"awaiting_processing", text_ready:false}},
  ],
  actionNode: {value:"ask"}, submitButton:{disabled:false}, activeRequest:null,
});
vm.runInContext(html.slice(html.indexOf("function renderQueryReadiness("),
  html.indexOf('documentsNode.addEventListener("change", renderQueryReadiness)')), context);
vm.runInContext("renderQueryReadiness()", context);
assert.equal(context.submitButton.disabled, true);
assert.match(nodes["#query-readiness-message"].textContent, /Prepare these documents.*Waiting.txt/);
assert.equal(nodes["#query-readiness-actions"].hidden, false);
context.documentsNode.selectedOptions = [{value:"1"}];
vm.runInContext("renderQueryReadiness()", context);
assert.equal(context.submitButton.disabled, false);
context.activeRequest = {};
vm.runInContext("renderQueryReadiness()", context);
assert.equal(context.submitButton.disabled, true);
context.activeRequest = null;
context.documentOptions = Array.from({length:101}, (_, index) => ({
  id:String(index), filename:"Ready.txt", processing:{state:"ready", text_ready:true},
}));
context.documentsNode.selectedOptions = context.documentOptions.map(entry => ({value:entry.id}));
vm.runInContext("renderQueryReadiness()", context);
assert.equal(context.submitButton.disabled, true);
assert.match(nodes["#query-readiness-message"].textContent, /at most 100 documents/);
context.actionNode.value = "visual_review";
vm.runInContext("renderQueryReadiness()", context);
assert.match(nodes["#query-readiness-message"].textContent, /Choose one document/);
"""
    result = subprocess.run(
        [shutil.which("node"), "-e", script], input=PAGE, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed for browser JavaScript tests")
def test_original_source_opens_cited_page_and_rejects_changed_or_invalid_source():
    script = r"""
const assert = require("node:assert/strict"), vm = require("node:vm");
const html = require("node:fs").readFileSync(0, "utf8");
const context = vm.createContext({
  sourceRequest:0, statusNode:{textContent:""}, previewDocument:null, directSource:false,
  documentOptions:[{id:"doc", filename:"Agreement.pdf"}],
  document:{querySelector:()=>({textContent:""})},
  fetch:async()=>({ok:true, json:async()=>({version_id:3, page_count:2})}),
  previewPage:{max:""}, previewDialogStatus:{textContent:"", hidden:true},
  previewDialog:{open:false, showModal(){this.open=true;}},
  updateViewerPage(){}, showPreviewPage(page){context.shownPage=page;},
});
vm.runInContext(html.slice(html.indexOf("async function openOriginalSource("),
  html.indexOf("function renderOverview(")), context);
(async()=>{
  await vm.runInContext('openOriginalSource("doc", 2, 3)', context);
  assert.equal(context.shownPage, 2);
  assert.equal(context.previewDialog.open, true);
  assert.equal(context.directSource, true);
  assert.equal(context.previewDocument.version, 3);
  assert.match(context.statusNode.textContent, /Source viewer opened/);
  context.previewDialog.open = false;
  context.shownPage = null;
  await vm.runInContext('openOriginalSource("doc", 2, 4)', context);
  assert.match(context.statusNode.textContent, /changed after the answer/);
  assert.equal(context.previewDialog.open, false);
  assert.equal(context.shownPage, null);
  await vm.runInContext('openOriginalSource("doc", 3, 3)', context);
  assert.match(context.statusNode.textContent, /cited page is not available/);
  assert.equal(context.previewDialog.open, false);
  assert.equal(context.shownPage, null);
})().catch(error=>{console.error(error); process.exit(1);});
"""
    result = subprocess.run(
        [shutil.which("node"), "-e", script], input=PAGE, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_import_file_reuses_identity_and_reports_errors(web_context, tmp_path):
    library, _, app, _ = web_context
    source = tmp_path / "import.txt"
    source.write_text("Original.")
    app.execute(request_payload([], action="import_file", file=str(source), question=""))
    document = next(item for item in library.list_documents() if item["source_path"] == str(source))
    original_version = document["current_version"]
    assert original_version is None
    source.write_text("Updated.")
    app.execute(request_payload([], action="import_file", file=str(source), question=""))
    assert next(item for item in library.list_documents() if item["id"] == document["id"])["current_version"] is None
    queued = next(item for item in app.options()["documents"] if item["id"] == document["id"])
    assert queued["processing"]["state"] == "awaiting_processing"
    with pytest.raises(DocumentQueryError, match="absolute"):
        app.execute(request_payload([], action="import_file", file="relative.txt", question=""))
    source.write_bytes(b"\xff")
    app.execute(request_payload([], action="import_file", file=str(source), question=""))
    assert next(item for item in library.list_documents() if item["id"] == document["id"])["current_version"] is None


def test_bulk_refreshes_before_processing_and_skips_failed_updated_source(web_context, tmp_path, monkeypatch):
    library, identifiers, app, _ = web_context
    folder = tmp_path / "folder"
    folder.mkdir()
    source = folder / "file.txt"
    source.write_text("Original.")
    identifier = library.ingest(source)
    app.update_folder("add_folder", str(folder))
    source.write_bytes(b"\xff")
    new = folder / "new.txt"
    new.write_text("New file.")
    factory = app.session_factory

    def create_session(document_ids, model):
        session = factory(document_ids, model)
        session.search.index.return_value = {"indexed_versions": 1, "reused_versions": 0}
        return session

    app.session_factory = create_session
    monkeypatch.setattr("document_web.prepare_notes", lambda library, search, model, ids, **kwargs: {
        "documents": [{"reused": False, "version_id": library.snapshots(ids)[0].version_id}],
    })
    response = app.execute(request_payload([], action="process_all", question=""))
    output = json.loads(response["formatted"])
    by_name = {item["filename"]: item for item in output["documents"]}
    assert by_name["file.txt"]["document_id"] == identifier
    assert by_name["file.txt"]["index"] == "skipped"
    assert by_name["file.txt"]["extraction"] == "failed"
    assert by_name["file.txt"]["error"] == "invalid_utf8"
    assert by_name["new.txt"]["notes"] == "prepared"
    assert response["coverage"]["failed_documents"] == 1


def test_selected_processing_retries_only_chosen_document(web_context, monkeypatch):
    library, identifiers, app, sessions = web_context
    factory = app.session_factory

    def create_session(document_ids, model):
        session = factory(document_ids, model)
        session.search.index.return_value = {"indexed_versions": 1, "reused_versions": 0}
        return session

    app.session_factory = create_session
    monkeypatch.setattr("document_web.prepare_notes", lambda library, search, model, ids, **kwargs: {
        "documents": [{"reused": False, "version_id": library.snapshots(ids)[0].version_id}],
    })
    response = app.execute(request_payload(identifiers, action="process_selected", question=""))
    assert [item["document_id"] for item in json.loads(response["formatted"])["documents"]] == identifiers[:1]
    sessions[0][2].search.index.assert_called_once_with(identifiers[:1])


def test_selected_processing_refreshes_only_selected_sources_and_skips_missing(web_context, tmp_path, monkeypatch):
    library, _, app, _ = web_context
    folder = tmp_path / "folder"
    folder.mkdir()
    first = folder / "first.txt"
    second = folder / "second.txt"
    first.write_text("First.")
    second.write_text("Second.")
    first_id, second_id = library.ingest(first), library.ingest(second)
    app.update_folder("add_folder", str(folder))
    first.unlink()
    second.write_text("Changed but not selected.")
    prior_version = library.snapshots([second_id])[0].version_id
    response = app.execute(request_payload([first_id], action="process_selected", question=""))
    result = json.loads(response["formatted"])
    assert result["documents"][0]["index"] == "skipped"
    assert result["refresh"][0]["error"] == "Source file is missing."
    assert library.snapshots([second_id])[0].version_id == prior_version


def test_folder_validation_and_unreadable_folder_are_explicit(web_context, tmp_path):
    _, _, app, _ = web_context
    with pytest.raises(DocumentQueryError, match="absolute"):
        app.update_folder("add_folder", "relative/path")
    with pytest.raises(DocumentQueryError, match="does not exist"):
        app.update_folder("add_folder", str(tmp_path / "missing"))
    folder = tmp_path / "folder"
    folder.mkdir()
    app.update_folder("add_folder", str(folder))
    folder.rmdir()
    result = app.refresh_folders()
    assert result["failed_folders"] == [str(folder)]
    assert result["results"][0]["error"] == "Folder cannot be read."


def test_processing_status_reports_saved_stages_per_current_version(web_context):
    from contextlib import closing

    library, identifiers, app, _ = web_context
    snapshot = library.snapshots([identifiers[0]])[0]
    with closing(library.connect()) as connection, connection:
        connection.execute("CREATE TABLE search_versions (version_id INTEGER, passage_count INTEGER)")
        connection.execute("INSERT INTO search_versions VALUES (?, 1)", (snapshot.version_id,))
        connection.execute("CREATE TABLE prepared_notes (version_id INTEGER, profile TEXT)")
        connection.execute("INSERT INTO prepared_notes VALUES (?, ?)",
                           (snapshot.version_id, json.dumps({"generator": "qwen3.5:4b"})))
    docs = {item["id"]: item for item in app.options()["documents"]}
    assert docs[identifiers[0]]["processing"]["index_saved"] is True
    assert docs[identifiers[0]]["processing"]["note_models"] == ["qwen3.5:4b"]
    assert docs[identifiers[1]]["processing"]["index_saved"] is False
    assert docs[identifiers[1]]["processing"]["note_models"] == []


def test_bulk_processing_continues_after_failure_and_reports_unavailable(web_context, tmp_path, monkeypatch):
    library, identifiers, app, sessions = web_context
    with pytest.raises(document_library.ExtractionError):
        library.ingest(tmp_path / "unavailable.invalid")
    prepare = Mock(side_effect=lambda library, search, model, ids, **kwargs: {
        "documents": [{"reused": False, "version_id": library.snapshots(ids)[0].version_id}],
    })
    monkeypatch.setattr("document_web.prepare_notes", prepare)
    factory = app.session_factory

    def create_session(document_ids, model):
        session = factory(document_ids, model)
        session.search.index.side_effect = [
            DocumentQueryError("Index failure"), {"indexed_versions": 1, "reused_versions": 0},
        ]
        return session

    app.session_factory = create_session
    response = app.execute(request_payload(
        identifiers, action="process_all", document_ids=[], question="", max_seconds=120,
    ))
    results = json.loads(response["formatted"])["documents"]
    assert [item["index"] for item in results] == ["failed", "indexed", "skipped"]
    assert [item["notes"] for item in results] == ["skipped", "prepared", "skipped"]
    assert results[0]["error"] == "Index failure"
    assert response["coverage"]["failed_documents"] == 2
    assert response["coverage"]["unavailable_documents"] == 1
    prepare.assert_called_once_with(library, sessions[0][2].search, sessions[0][2].model,
                                    [identifiers[1]], max_seconds=120, log_prompts=False)


def test_bulk_processing_handles_more_than_four_documents_and_independent_stages(web_context, tmp_path, monkeypatch):
    library, identifiers, app, sessions = web_context
    for number in range(3):
        source = tmp_path / f"extra-{number}.txt"
        source.write_text(f"Document {number}")
        identifiers.append(library.ingest(source))
    reuse = iter([False, True, True, True, True])
    prepare = Mock(side_effect=lambda library, search, model, ids, **kwargs: {
        "documents": [{"reused": next(reuse), "version_id": library.snapshots(ids)[0].version_id}],
    })
    monkeypatch.setattr("document_web.prepare_notes", prepare)
    factory = app.session_factory

    def create_session(document_ids, model):
        session = factory(document_ids, model)
        session.search.index.side_effect = [
            {"indexed_versions": 0, "reused_versions": 1},
            {"indexed_versions": 1, "reused_versions": 0},
            *[{"indexed_versions": 0, "reused_versions": 1} for _ in range(3)],
        ]
        return session

    app.session_factory = create_session
    response = app.execute(request_payload(identifiers, action="process_all", document_ids=[], question=""))
    results = json.loads(response["formatted"])["documents"]
    assert len(results) == 5
    assert (results[0]["index"], results[0]["notes"]) == ("reused", "prepared")
    assert (results[1]["index"], results[1]["notes"]) == ("indexed", "reused")
    assert sessions[0][2].search.index.call_count == prepare.call_count == 5


def test_bulk_processing_continues_after_note_preparation_failure(web_context, monkeypatch):
    _, identifiers, app, _ = web_context
    def prepare_notes(library, search, model, ids, **kwargs):
        if ids[0] == identifiers[0]:
            raise DocumentQueryError("Preparation failure")
        return {"documents": [{"reused": False, "version_id": library.snapshots(ids)[0].version_id}]}

    prepare = Mock(side_effect=prepare_notes)
    monkeypatch.setattr("document_web.prepare_notes", prepare)
    factory = app.session_factory

    def create_session(document_ids, model):
        session = factory(document_ids, model)
        session.search.index.return_value = {"indexed_versions": 0, "reused_versions": 1}
        return session

    app.session_factory = create_session
    response = app.execute(request_payload(identifiers, action="process_all", document_ids=[], question=""))
    results = json.loads(response["formatted"])["documents"]
    assert results[0]["notes"] == "failed"
    assert results[0]["error"] == "Preparation failure"
    assert results[1]["notes"] == "prepared"
    assert response["coverage"]["failed_documents"] == 1


def test_bulk_progress_identifies_current_document(web_context, monkeypatch):
    from document_progress import progress_callback

    _, identifiers, app, _ = web_context
    factory = app.session_factory

    def create_session(document_ids, model):
        session = factory(document_ids, model)
        session.search.index.return_value = {"indexed_versions": 0, "reused_versions": 1}
        return session

    app.session_factory = create_session
    monkeypatch.setattr("document_web.prepare_notes", Mock(
        side_effect=lambda library, search, model, ids, **kwargs: {
            "documents": [{"reused": True, "version_id": library.snapshots(ids)[0].version_id}],
        },
    ))
    progress = []
    token = progress_callback.set(progress.append)
    try:
        app.execute(request_payload(identifiers, action="process_all", document_ids=[], question=""))
    finally:
        progress_callback.reset(token)
    assert any("Document 1/2: checking search index" in item for item in progress)
    assert any("Document 2/2: checking prepared notes" in item for item in progress)


def test_bulk_processing_reports_document_version_changed_during_preparation(web_context, monkeypatch):
    library, identifiers, app, _ = web_context
    factory = app.session_factory

    def create_session(document_ids, model):
        session = factory(document_ids, model)
        session.search.index.return_value = {"indexed_versions": 0, "reused_versions": 1}
        return session

    def prepare(library, search, model, ids, **kwargs):
        if ids[0] == identifiers[0]:
            path = Path(library.list_documents()[0]["source_path"])
            path.write_text("A revised document.")
            library.ingest(path)
        return {"documents": [{"reused": False, "version_id": library.snapshots(ids)[0].version_id}]}

    app.session_factory = create_session
    monkeypatch.setattr("document_web.prepare_notes", prepare)
    response = app.execute(request_payload(identifiers, action="process_all", document_ids=[], question=""))
    results = json.loads(response["formatted"])["documents"]
    assert results[0]["index"] == "failed"
    assert "version changed" in results[0]["error"]
    assert results[1]["notes"] == "prepared"
    assert response["coverage"]["failed_documents"] == 1


@pytest.mark.parametrize("changes", [
    {"document_ids": ["one"]},
    {"model": MEDICAL_MODEL},
    {"max_seconds": 29},
    {"pages": [1]},
])
def test_bulk_processing_rejects_invalid_requests(web_context, changes):
    _, identifiers, app, _ = web_context
    payload = request_payload(identifiers, action="process_all", document_ids=[], question="")
    payload.update(changes)
    with pytest.raises(DocumentQueryError):
        app.execute(payload)


def test_bulk_processing_honors_cancellation(web_context, monkeypatch):
    from document_cancellation import RequestCancelled

    _, identifiers, app, _ = web_context
    monkeypatch.setattr("document_web.prepare_notes", Mock(side_effect=RequestCancelled("Cancelled")))
    factory = app.session_factory

    def create_session(document_ids, model):
        session = factory(document_ids, model)
        session.search.index.return_value = {"indexed_versions": 1, "reused_versions": 0}
        return session

    app.session_factory = create_session
    with pytest.raises(RequestCancelled):
        app.execute(request_payload(identifiers, action="process_all", document_ids=[], question=""))


def test_prepared_answer_warns_for_partial_not_clean_extraction(web_context):
    _, identifiers, app, sessions = web_context
    app.execute(request_payload(identifiers))
    session = sessions[0][2]

    def answer(question, presentation, *, log_prompts=False, use_prepared_notes=False):
        session.previous_result = AnswerResult("Answer", [], {
            "documents": [
                {"version_id": 1, "quality": {"status": "extracted", "issues": []}},
                {"version_id": 2, "quality": {"status": "partial", "issues": ["ocr_text_requires_review"]}},
            ],
        })
        return "Answer"

    session.execute = answer
    result = app.execute(request_payload(identifiers, use_prepared_notes=True))
    assert any("version 2" in warning for warning in result["warnings"])
    assert not any("version 1" in warning for warning in result["warnings"])


@pytest.mark.parametrize("changes", [
    {"action": "summarize", "use_prepared_notes": True},
    {"use_prepared_notes": "true"},
    {"use_prepared_notes": True, "model": MEDICAL_MODEL},
    {"action": "prepare", "model": MEDICAL_MODEL},
])
def test_prepared_notes_reject_unsupported_requests(web_context, changes):
    _, identifiers, app, _ = web_context
    with pytest.raises(DocumentQueryError):
        app.execute(request_payload(identifiers, **changes))


def test_summarize_action_uses_existing_synthesis_service(web_context, monkeypatch):
    _, identifiers, app, sessions = web_context
    synthesized = AnswerResult("Summary", [], {"operation": "summarize"})
    call = Mock(return_value=synthesized)
    monkeypatch.setattr("document_web.synthesize", call)

    result = app.execute(request_payload(
        identifiers, action="summarize", document_ids=identifiers, log_prompts=True,
    ))

    assert "Summary" in result["formatted"]
    call.assert_called_once_with(
        app.library, sessions[0][2].model, "summarize", "What is stated?", identifiers,
        log_prompts=True, resume=True,
    )


@pytest.mark.parametrize("seconds", [0, 29, 7201, True, 30.5, None, "600"])
def test_synthesis_budget_rejects_invalid_values(web_context, seconds):
    _, identifiers, app, _ = web_context
    with pytest.raises(DocumentQueryError, match="time budget"):
        app.execute(request_payload(identifiers, action="summarize", max_seconds=seconds))


def test_synthesis_budget_is_forwarded_and_rejected_for_other_actions(web_context, monkeypatch):
    _, identifiers, app, sessions = web_context
    call = Mock(return_value=AnswerResult("Summary", [], {"operation": "summarize"}))
    monkeypatch.setattr("document_web.synthesize", call)
    app.execute(request_payload(identifiers, action="summarize", max_seconds=1200))
    call.assert_called_once_with(app.library, sessions[0][2].model, "summarize",
                                 "What is stated?", identifiers[:1], log_prompts=False,
                                 max_seconds=1200, resume=True)
    with pytest.raises(DocumentQueryError, match="time budget"):
        app.execute(request_payload(identifiers, action="ask", max_seconds=600))


@pytest.mark.parametrize("fresh", [True, False])
def test_synthesis_fresh_option_controls_checkpoint_reuse(web_context, monkeypatch, fresh):
    _, identifiers, app, sessions = web_context
    call = Mock(return_value=AnswerResult("Summary", [], {"operation": "summarize"}))
    monkeypatch.setattr("document_web.synthesize", call)
    app.execute(request_payload(identifiers, action="summarize", fresh=fresh, max_seconds=1200))
    call.assert_called_once_with(app.library, sessions[0][2].model, "summarize",
                                 "What is stated?", identifiers[:1], log_prompts=False,
                                 max_seconds=1200, resume=not fresh)


@pytest.mark.parametrize("action,fresh", [("summarize", None), ("summarize", 1), ("ask", True)])
def test_synthesis_fresh_option_rejects_invalid_values(web_context, action, fresh):
    _, identifiers, app, _ = web_context
    with pytest.raises(DocumentQueryError, match="Start from scratch"):
        app.execute(request_payload(identifiers, action=action, fresh=fresh))


def test_visual_review_routes_explicit_pages_without_session_or_prompt_logging(web_context, monkeypatch):
    _, identifiers, app, sessions = web_context
    app.processing.publish(identifiers[0], app.library.snapshots(identifiers[:1])[0].version_id,
                           index_profile(document_web.EMBEDDING_MODEL), None, [], visual_ready=True)
    result = {"formatted": "Page 1", "coverage": {}, "evidence": [], "warnings": [], "previews": []}
    review = Mock(return_value=result)
    monkeypatch.setattr("document_web.visual_review", review)
    payload = request_payload(identifiers, action="visual_review", pages=[1])
    assert app.execute(payload) == result
    review.assert_called_once_with(app.library, identifiers[0], "What is stated?", [1], prepared_only=True)
    assert not sessions
    with pytest.raises(DocumentQueryError, match="no prompt logging"):
        app.execute(dict(payload, log_prompts=True))
    with pytest.raises(DocumentQueryError, match="exactly one"):
        app.execute(dict(payload, document_ids=identifiers))
    with pytest.raises(DocumentQueryError, match="only supported"):
        app.execute(request_payload(identifiers, pages=[1]))


def test_local_http_server_serves_ui_and_blocks_cross_origin_posts(web_context):
    _, identifiers, app, _ = web_context
    server = LocalHTTPServer(0, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        address = f"127.0.0.1:{server.server_port}"
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        connection.request("GET", "/", headers={"Host": address})
        response = connection.getresponse()
        page = response.read().decode()
        assert response.status == 200
        assert 'id="documents"' in page
        assert 'id="action"' in page
        assert 'id="log-prompts"' in page
        assert 'type="checkbox">' in page
        assert "document excerpts, and model responses in the application log" in page
        assert "textContent" in page
        assert "#result pre { white-space: pre-wrap; overflow-wrap: anywhere; max-width: 100%; }" in page
        assert "resultNode.replaceChildren();" in page
        assert "resultNode.replaceChildren(turn);" in page
        assert "resultNode.append(turn)" not in page
        assert response.getheader("Content-Security-Policy")

        connection.request(
            "GET", "/api/options", headers={"Host": address},
        )
        response = connection.getresponse()
        options = json.loads(response.read())
        assert response.status == 200
        assert options["documents"][0]["filename"] == "first.txt"

        body = json.dumps(request_payload(identifiers)).encode()
        connection.request(
            "POST", "/api/query", body,
            headers={
                "Host": address,
                "Origin": "http://example.invalid",
                "Content-Type": "application/json",
                "X-Archive-It-Request": "1",
            },
        )
        response = connection.getresponse()
        assert response.status == 403
        assert json.loads(response.read())["error"] == "Request origin is not allowed."
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_local_http_server_accepts_same_origin_query_posts(web_context):
    _, identifiers, app, _ = web_context
    server = LocalHTTPServer(0, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        address = f"127.0.0.1:{server.server_port}"
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        body = json.dumps(request_payload(identifiers)).encode()
        connection.request(
            "POST", "/api/query", body,
            headers={
                "Host": address,
                "Origin": f"http://{address}",
                "Content-Type": "application/json",
                "X-Archive-It-Request": "1",
            },
        )
        response = connection.getresponse()
        result = json.loads(response.read())
        assert response.status == 200
        assert "Answer to: What is stated?" in result["formatted"]
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed for browser JavaScript tests")
def test_enlarged_preview_controls():
    script = r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
const page = require("node:fs").readFileSync(0, "utf8");
const viewer = page.slice(page.indexOf("let previewZoom = 100;"),
                          page.indexOf("function clearVisualPreview("));
function element() {
  return {
    events: {}, style: {}, dataset: {}, scrollLeft: 0, scrollTop: 0,
    addEventListener(name, callback) { this.events[name] = callback; },
    removeAttribute(name) { delete this[name]; },
  };
}
const previewImage = element(), previewDialog = element(), previewViewport = element();
const previewEnlarged = element(), previewDialogStatus = element(), previewZoomLevel = element();
const viewerPrevious = element(), viewerNext = element(), viewerPage = element(), viewerPageCount = element();
const previewDocument = {page: 2, count: 3};
const requestedPages = [];
const source = {src: "/page.png", alt: "Original document page 2", hidden: false};
previewImage.querySelector = () => source;
previewDialog.showModal = () => { previewDialog.open = true; };
previewDialog.close = () => { previewDialog.open = false; previewDialog.events.close(); };
previewDialog.getBoundingClientRect = () => ({width: 600, height: 500});
const pan = element();
pan.dataset = {panX: "120", panY: "0"};
previewDialog.querySelectorAll = () => [pan];
previewViewport.clientWidth = 600;
previewViewport.clientHeight = 400;
previewViewport.setPointerCapture = () => {};
previewViewport.scrollBy = (x, y) => { previewViewport.scrollLeft += x; previewViewport.scrollTop += y; };
previewEnlarged.naturalWidth = 1000;
previewEnlarged.naturalHeight = 1500;
const controls = {};
const document = {querySelector: selector => controls[selector] ||= element()};
let onResize;
vm.runInNewContext(viewer, {
  document, previewImage, previewDialog, previewViewport, previewEnlarged,
  previewDialogStatus, previewZoomLevel, viewerPrevious, viewerNext, viewerPage, viewerPageCount,
  previewDocument, previewRequest: 1, showPreviewPage: page => requestedPages.push(page),
  ResizeObserver: class { constructor(callback) { onResize = callback; } observe() {} },
});
previewImage.events.click();
assert.equal(previewDialog.open, true);
assert.equal(previewEnlarged.src, source.src);
assert.equal(previewEnlarged.alt, source.alt);
previewEnlarged.events.load();
assert.equal(previewEnlarged.style.width, "266px");
previewViewport.clientHeight = 300;
onResize();
assert.equal(previewEnlarged.style.width, "200px");
previewViewport.clientHeight = 400;
onResize();
assert.equal(viewerPage.value, "2");
assert.equal(viewerPageCount.textContent, "of 3");
viewerNext.events.click();
viewerPrevious.events.click();
assert.deepEqual(requestedPages, [3, 1]);
viewerPage.value = "4";
controls["#viewer-go"].events.click();
assert.match(previewDialogStatus.textContent, /Enter a page from 1 to 3/);
viewerPage.value = "3";
controls["#viewer-go"].events.click();
assert.deepEqual(requestedPages, [3, 1, 3]);
controls["#preview-zoom-in"].events.click();
assert.equal(previewEnlarged.style.width, "333px");
for (let i = 0; i < 20; i++) controls["#preview-zoom-out"].events.click();
assert.equal(previewZoomLevel.textContent, "50%");
assert.equal(controls["#preview-zoom-out"].disabled, true);
controls["#preview-zoom-reset"].events.click();
assert.equal(previewZoomLevel.textContent, "100%");
controls["#preview-larger"].events.click();
assert.equal(previewDialog.style.width, "720px");
pan.events.click();
assert.equal(previewViewport.scrollLeft, 120);
previewViewport.events.pointerdown({button: 0, pointerId: 1, clientX: 100, clientY: 100, preventDefault() {}});
previewViewport.events.pointermove({pointerId: 1, clientX: 80, clientY: 90});
assert.equal(previewViewport.scrollLeft, 140);
assert.equal(previewViewport.scrollTop, 10);
previewViewport.events.pointerup({pointerId: 1});
previewEnlarged.events.error();
assert.match(previewDialogStatus.textContent, /Could not load/);
controls["#preview-close"].events.click();
assert.equal(previewDialog.open, false);
assert.equal(previewEnlarged.src, undefined);
previewImage.events.click();
previewDialog.events.keydown({key: "Escape", preventDefault() {}});
assert.equal(previewDialog.open, false);
"""
    node = shutil.which("node")
    assert node is not None
    result = subprocess.run(
        [node, "-e", script], input=PAGE, capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed for browser JavaScript tests")
def test_visual_preview_loads_before_review_and_tracks_selection():
    script = r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
const page = require("node:fs").readFileSync(0, "utf8");
const preview = page.slice(page.indexOf("function clearVisualPreview("),
                           page.indexOf('modelNode.addEventListener("change"'));
function element() {
  return {
    hidden: true, disabled: false, value: "", textContent: "", children: [], events: {},
    addEventListener(name, callback) { this.events[name] = callback; },
    replaceChildren(...children) { this.children = children; },
  };
}
const previewStatus = element(), previewControls = element(), previewPage = element();
const previewImage = element(), previewPrevious = element(), previewNext = element();
const previewGo = element(), pagesNode = element(), pageCountNode = element();
let response = {page_count: 2, max_pages: 1000, version_id: 7};
const document = {
  createElement: () => element(),
  querySelector: selector => {
    assert.equal(selector, "#preview-go");
    return previewGo;
  },
};
const documentsNode = {selectedOptions: [{value: "first"}]};
const context = vm.createContext({
  document, documentsNode, pagesNode, pageCountNode, previewStatus, previewControls,
  previewPage, previewImage, previewPrevious, previewNext, previewDialog: {open: false}, URLSearchParams,
  previewRequest: 0, previewDocument: null, pageRequest: 0, pageEdit: 0, directSource: false,
  pageDocument: null, maxVisualPages: 0, actionNode: {value: "visual_review"},
  fetch: async () => ({ok: true, json: async () => response}),
});
vm.runInContext(preview, context);
(async () => {
  await vm.runInContext("updateVisualPages()", context);
  assert.equal(previewControls.hidden, false);
  assert.equal(pagesNode.value, "1-2");
  assert.equal(previewImage.children[0].src,
    "/api/visual-preview?document_id=first&version=7&page=1");
  previewImage.children[0].events.load();
  assert.equal(previewStatus.textContent, "Showing page 1 of 2.");
  assert.equal(previewPrevious.disabled, true);
  const firstImage = previewImage.children[0];
  context.previewDialog.open = true;
  context.previewEnlarged = element();
  context.previewDialogStatus = element();
  context.previewViewport = element();
  context.updateViewerPage = () => {};
  let enlargedImage;
  context.loadEnlargedPreview = image => { enlargedImage = image; };
  previewNext.events.click();
  assert.match(previewImage.children[0].src, /page=2$/);
  assert.equal(previewNext.disabled, true);
  firstImage.events.load();
  assert.equal(enlargedImage, undefined);
  previewImage.children[0].events.load();
  assert.equal(enlargedImage, previewImage.children[0]);
  context.previewDialog.open = false;
  previewPage.value = "3";
  previewGo.events.click();
  assert.equal(previewStatus.textContent, "Enter a preview page from 1 to 2.");
  const staleImage = previewImage.children[0];
  documentsNode.selectedOptions = [];
  await vm.runInContext("updateVisualPages()", context);
  staleImage.events.load();
  assert.equal(previewControls.hidden, true);
  assert.equal(previewImage.children.length, 0);
  assert.match(previewStatus.textContent, /Select one/);
  response = {page_count: 1, max_pages: 1000, version_id: 9};
  documentsNode.selectedOptions = [{value: "second"}];
  await vm.runInContext("updateVisualPages()", context);
  assert.match(previewImage.children[0].src, /document_id=second&version=9&page=1$/);
  previewImage.children[0].events.error();
  assert.match(previewStatus.textContent, /Could not load the preview/);
  documentsNode.selectedOptions = [{value: "first"}, {value: "second"}];
  await vm.runInContext("updateVisualPages()", context);
  assert.equal(previewImage.children.length, 0);
  assert.match(previewStatus.textContent, /Select one/);

  let resolveOld;
  context.fetch = () => new Promise(resolve => { resolveOld = resolve; });
  documentsNode.selectedOptions = [{value: "first"}];
  const oldRequest = vm.runInContext("updateVisualPages()", context);
  context.fetch = async () => ({ok: true, json: async () => response});
  documentsNode.selectedOptions = [{value: "second"}];
  await vm.runInContext("updateVisualPages()", context);
  resolveOld({ok: true, json: async () => ({page_count: 2, max_pages: 1000, version_id: 7})});
  await oldRequest;
  assert.match(previewImage.children[0].src, /document_id=second&version=9&page=1$/);

  context.fetch = async () => ({ok: false, json: async () => ({error: "Unsupported document."})});
  documentsNode.selectedOptions = [{value: "unsupported"}];
  await vm.runInContext("updateVisualPages()", context);
  assert.equal(previewStatus.textContent, "Unsupported document.");
  assert.equal(previewImage.children.length, 0);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    node = shutil.which("node")
    assert node is not None
    result = subprocess.run(
        [node, "-e", script], input=PAGE, capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_processing_buttons_choose_repository_or_selection():
    script = r"""
const vm = require("node:vm");
const assert = require("node:assert/strict");
let html = "";
process.stdin.setEncoding("utf8");
process.stdin.on("data", chunk => html += chunk);
process.stdin.on("end", () => {
  const start = html.indexOf("  const processAll = event.submitter");
  const end = html.indexOf('  if (["summarize", "compare", "prepare"].includes(payload.action))', start);
  assert.ok(start >= 0 && end > start);
  for (const kind of ["repository", "selected", "run"]) {
    const processAllButton = {};
    const processSelectedButton = {};
    const nodes = {
      "#action": {value: "process_selected"}, "#model": {value: "qwen3.5:4b"},
      "#format": {value: "prose"}, "#question": {value: ""},
      "#include-notes": {checked: false}, "#rebuild-index": {checked: false}
    };
    const context = vm.createContext({
      event: {submitter: kind === "repository" ? processAllButton : kind === "selected" ? processSelectedButton : {}},
      processAllButton, processSelectedButton, currentPage: "processing", actionNode: nodes["#action"],
      documentsNode: {selectedOptions: kind === "repository" ? [] : [{value: "document"}]},
      document: {querySelector: selector => nodes[selector]},
      logPromptsNode: {checked: false}, bulkBudgetNode: {value: "600"}, statusNode: {textContent: ""}
    });
    const payload = vm.runInContext("(function() {" + html.slice(start, end) + "; return payload; })()", context);
    assert.ok(payload, kind + " must submit rather than reject an empty repository selection");
    assert.equal(payload.action, kind === "repository" ? "process_all" : "process_selected");
    assert.equal(payload.document_ids.length, kind === "repository" ? 0 : 1);
    assert.equal(payload.include_notes, false);
  }
});
"""
    node = shutil.which("node")
    assert node is not None
    result = subprocess.run([node, "-e", script], input=PAGE, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_visual_page_count_endpoint_uses_stored_pdf_and_reports_errors(tmp_path, monkeypatch):
    source = tmp_path / "pages.pdf"
    with Image.new("RGB", (20, 20), "white") as first, Image.new("RGB", (20, 20), "black") as second:
        first.save(source, format="PDF", save_all=True, append_images=[second])
    monkeypatch.setattr(document_library, "safely_extract", lambda *_: Extraction([], [], "complete", False))
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    identifier = library.ingest(source)
    source.write_bytes(b"changed")
    server = LocalHTTPServer(0, DocumentWebApp(library))
    version_id = library.snapshots([identifier])[0].version_id
    server.app.processing.save_page(version_id, 1, b"partially prepared")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        connection.request("GET", f"/api/visual-pages?document_id={identifier}")
        response = connection.getresponse()
        assert response.status == 200
        assert json.loads(response.read()) == {
            "page_count": 2, "max_pages": 1000,
            "version_id": library.snapshots([identifier])[0].version_id,
        }
        server.app.processing.set_page_count(version_id, 2)
        monkeypatch.setattr(document_web, "page_count", Mock(side_effect=AssertionError("use saved full count")))
        connection.request("GET", f"/api/visual-pages?document_id={identifier}")
        response = connection.getresponse()
        assert response.status == 200
        assert json.loads(response.read())["page_count"] == 2
        connection.request("GET", "/api/visual-pages?document_id=missing")
        response = connection.getresponse()
        assert response.status == 400
        assert "no current version" in json.loads(response.read())["error"]
        connection.request("GET", "/api/visual-pages?document_id=x&document_id=y")
        response = connection.getresponse()
        assert response.status == 400
        assert "exactly one" in json.loads(response.read())["error"]
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_visual_preview_endpoint_checks_version_and_returns_page(tmp_path, monkeypatch):
    source = tmp_path / "page.png"
    Image.new("RGB", (20, 20), "white").save(source)
    monkeypatch.setattr(document_library, "safely_extract", lambda *_: Extraction([], [], "complete", False))
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    identifier = library.ingest(source)
    version_id = library.snapshots([identifier])[0].version_id
    server = LocalHTTPServer(0, DocumentWebApp(library))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        url = f"/api/visual-preview?document_id={identifier}&version={version_id}&page=1"
        connection.request("GET", url)
        response = connection.getresponse()
        assert response.status == 200
        assert response.getheader("Content-Type") == "image/png"
        assert response.read().startswith(b"\x89PNG\r\n\x1a\n")
        connection.request("GET", f"/api/visual-preview?document_id={identifier}&version=0&page=1")
        response = connection.getresponse()
        assert response.status == 400
        assert "version changed" in json.loads(response.read())["error"]
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_idle_browser_connection_does_not_block_another_browser(web_context):
    _, _, app, _ = web_context
    server = LocalHTTPServer(0, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    idle = socket.create_connection(("127.0.0.1", server.server_port))
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=2)
    try:
        connection.request("GET", "/")
        response = connection.getresponse()
        assert response.status == 200
        assert response.getheader("Connection") == "close"
        response.read()
    finally:
        idle.close()
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize("error", [BrokenPipeError(), ConnectionResetError(), ConnectionAbortedError()])
def test_browser_disconnect_is_logged_without_traceback(monkeypatch, error):
    handler = object.__new__(RequestHandler)
    monkeypatch.setattr(
        "http.server.BaseHTTPRequestHandler.handle", Mock(side_effect=error),
    )
    logged = Mock()
    monkeypatch.setattr("document_web.LOGGER.info", logged)
    handler.handle()
    assert handler.close_connection
    logged.assert_called_once_with("Browser disconnected before the response completed")


def test_active_query_keeps_pages_responsive_and_rejects_concurrent_queries(web_context):
    _, identifiers, app, _ = web_context
    started, release = threading.Event(), threading.Event()
    original_execute = app.execute

    def execute(payload):
        started.set()
        assert release.wait(5)
        return original_execute(payload)

    app.execute = Mock(side_effect=execute)
    server = LocalHTTPServer(0, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    address = f"http://127.0.0.1:{server.server_port}"
    headers = {
        "Origin": address, "Content-Type": "application/json", "X-Archive-It-Request": "1",
    }
    first = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    other = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=2)
    body = json.dumps(request_payload(identifiers))
    try:
        first.request("POST", "/api/query", body, headers)
        assert started.wait(2)
        other.request("GET", "/")
        response = other.getresponse()
        assert response.status == 200
        response.read()
        other.request("POST", "/api/query", body, headers)
        response = other.getresponse()
        assert response.status == 409
        assert "Another query is running" in json.loads(response.read())["error"]
        assert app.execute.call_count == 1
        release.set()
        response = first.getresponse()
        assert response.status == 200
        response.read()
        other.request("POST", "/api/query", body, headers)
        response = other.getresponse()
        assert response.status == 200
        response.read()
    finally:
        release.set()
        first.close()
        other.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_cancel_targets_active_request_and_waits_for_safe_boundary(web_context):
    _, identifiers, app, _ = web_context
    started, release = threading.Event(), threading.Event()
    original_execute = app.execute

    def execute(payload):
        started.set()
        assert release.wait(5)
        check_cancelled()
        return original_execute(payload)

    app.execute = Mock(side_effect=execute)
    server = LocalHTTPServer(0, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    address = f"http://127.0.0.1:{server.server_port}"
    headers = {"Origin": address, "Content-Type": "application/json", "X-Archive-It-Request": "1"}
    request_id = str(uuid4())
    query = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    control = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        query.request("POST", "/api/query", json.dumps(request_payload(identifiers)),
                      {**headers, "X-Archive-It-Request-Id": request_id})
        assert started.wait(2)
        control.request("POST", "/api/cancel", json.dumps({"request_id": str(uuid4())}), headers)
        response = control.getresponse()
        assert response.status == 409
        response.read()
        control.request("POST", "/api/cancel", json.dumps({"request_id": request_id}),
                        {**headers, "Origin": "http://example.invalid"})
        response = control.getresponse()
        assert response.status == 403
        response.read()
        control.request("POST", "/api/cancel", json.dumps({"request_id": request_id}), headers)
        response = control.getresponse()
        assert response.status == 200
        assert json.loads(response.read())["status"] == "cancellation_requested"
        control.request("POST", "/api/query", json.dumps(request_payload(identifiers)), headers)
        response = control.getresponse()
        assert response.status == 409
        response.read()
        release.set()
        response = query.getresponse()
        assert response.status == 409
        assert json.loads(response.read())["cancelled"] is True
        control.request("POST", "/api/query", json.dumps(request_payload(identifiers)), headers)
        response = control.getresponse()
        assert response.status == 200
        response.read()
    finally:
        release.set()
        query.close()
        control.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_progress_is_scoped_to_active_request(web_context):
    _, identifiers, app, _ = web_context
    started, release = threading.Event(), threading.Event()
    original_execute = app.execute

    def execute(payload):
        for number in range(25):
            report_progress(f"step {number}")
        report_progress("planning; active model=test-model")
        report_progress("retrieving evidence")
        report_progress("synthesis reduce_1: 2/8 batches; 3 model calls; 1 checkpoints reused")
        report_progress("synthesis reduce_1: 2/8 batches; 3 model calls; 1 checkpoints reused")
        started.set()
        assert release.wait(5)
        return original_execute(payload)

    app.execute = Mock(side_effect=execute)
    server = LocalHTTPServer(0, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    address = f"http://127.0.0.1:{server.server_port}"
    headers = {"Origin": address, "Content-Type": "application/json", "X-Archive-It-Request": "1"}
    request_id = str(uuid4())
    query = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    control = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        query.request("POST", "/api/query", json.dumps(request_payload(identifiers)),
                      {**headers, "X-Archive-It-Request-Id": request_id})
        assert started.wait(2)
        control.request("GET", f"/api/progress?request_id={request_id}")
        response = control.getresponse()
        assert response.status == 200
        progress = json.loads(response.read())
        assert "reduce_1: 2/8" in progress["progress"]
        assert len(progress["history"]) == 20
        assert progress["history"][0] == "step 8"
        assert progress["history"][-3:] == [
            "planning; active model=test-model", "retrieving evidence",
            "synthesis reduce_1: 2/8 batches; 3 model calls; 1 checkpoints reused",
        ]
        assert isinstance(progress["elapsed_seconds"], int) and progress["elapsed_seconds"] >= 0
        control.request("GET", f"/api/progress?request_id={uuid4()}")
        response = control.getresponse()
        assert response.status == 404
        response.read()
        release.set()
        assert query.getresponse().status == 200
        query.close()
        control.request("GET", f"/api/progress?request_id={request_id}")
        response = control.getresponse()
        assert response.status == 404
        response.read()
    finally:
        release.set()
        query.close()
        control.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed for browser JavaScript tests")
def test_activity_steps_describe_observed_progress_without_claiming_success():
    script = r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
const page = require("node:fs").readFileSync(0, "utf8");
const helpers = page.slice(page.indexOf("function progressDescription("),
                           page.indexOf("function finishTracking("));
const activitySteps = {
  items: [], hidden: true,
  replaceChildren() { this.items = []; },
  append(item) { this.items.push(item.textContent); },
};
const document = {createElement: () => ({textContent: ""})};
const context = vm.createContext({document, activitySteps});
vm.runInContext(helpers, context);
assert.match(vm.runInContext(`progressDescription(
  "answer: batch 1, request 2, attempt 2/2; active model=qwen3.5:4b")`, context),
  /Retrying the answer \(batch 1; attempt 2 of 2\)/);
assert.match(vm.runInContext(`progressDescription(
  "synthesis input: 2/8 batches; 3 model calls; 1 checkpoints reused")`, context),
  /Processing document batches: 2 of 8/);
vm.runInContext(`showActivitySteps(["planning; active model=test", "retrieving evidence",
  "Focused answer: retrying after incomplete response", "answer: batch 1, request 2, attempt 2/2; active model=qwen"], true)`, context);
assert.equal(activitySteps.items.length, 3);
assert.match(activitySteps.items[2], /retrying after incomplete response/);
assert.ok(activitySteps.items.every(item => item.startsWith("Earlier:")));
vm.runInContext(`showActivitySteps(["retrieving evidence"], false)`, context);
assert.equal(activitySteps.items[0], "Last update: retrieving evidence");
"""
    node = shutil.which("node")
    assert node is not None
    result = subprocess.run(
        [node, "-e", script], input=PAGE, capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed for browser JavaScript tests")
def test_disconnected_browser_request_can_be_recovered_and_cancelled():
    script = r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
const page = require("node:fs").readFileSync(0, "utf8");
const tracking = page.slice(page.indexOf("let pageRequest = 0;"),
                            page.indexOf('pagesNode.addEventListener("input"'));
const cancellation = page.slice(page.indexOf('cancelButton.addEventListener("click"'),
                                page.indexOf('resetButton.addEventListener("click"'));
const restore = page.slice(page.indexOf("const savedRequestId ="),
                           page.lastIndexOf("loadOptions().catch"));
const values = new Map();
const storage = {
  setItem: (key, value) => values.set(key, value),
  getItem: key => values.get(key) ?? null,
  removeItem: key => values.delete(key),
};
let active = true;
let cancelled = null;
let now = 0;
let optionsRefreshes = 0;
const fetch = async (url, options) => {
  if (url === "/api/cancel") {
    cancelled = JSON.parse(options.body).request_id;
    active = false;
    return {ok: true, json: async () => ({status: "cancellation_requested"})};
  }
  return active
    ? {ok: true, status: 200, json: async () => ({
        progress: "working", history: ["Starting request...", "working"], elapsed_seconds: 3,
      })}
    : {ok: false, status: 404};
};
function browser() {
  const cancelButton = {
    disabled: true,
    addEventListener: (_, callback) => { cancelButton.click = callback; },
  };
  const guidedControls = [{disabled: false}, {disabled: false}];
  const context = vm.createContext({
    sessionStorage: storage, fetch, cancelButton,
    document: {createElement: () => ({textContent: ""}), querySelectorAll: () => guidedControls},
    guidedControls,
    activitySpinner: {hidden: true}, activityTitle: {hidden: true, textContent: ""},
    activityElapsed: {hidden: true, textContent: ""},
    activitySteps: {hidden: true, replaceChildren() {}, append() {}},
    submitButton: {disabled: false}, processAllButton: {disabled: false},
    processSelectedButton: {disabled: false}, resetButton: {disabled: false},
    addFolderButton: {disabled: false}, browseFolderButton: {disabled: false}, removeFolderButton: {disabled: false},
    refreshFoldersButton: {disabled: false}, importFileButton: {disabled: false},
    loadOptions: async () => { optionsRefreshes++; },
    renderQueryReadiness() {},
    statusNode: {textContent: ""},
    performance: {now: () => now},
    setInterval: callback => { context.tick = callback; return 1; }, clearInterval: () => {}, encodeURIComponent,
  });
  vm.runInContext(tracking + cancellation, context);
  return context;
}
(async () => {
  const original = browser();
  vm.runInContext('startTracking({id:"original-id", cancelling:false, detached:true})', original);
  assert.ok(original.guidedControls.every(button => button.disabled));
  assert.equal(original.activityElapsed.textContent, "Elapsed: checking...");
  assert.equal(original.activityElapsed.hidden, false);
  await vm.runInContext("pollProgress(activeRequest)", original);
  assert.match(original.activityTitle.textContent, /Reconnected/);
  assert.equal(original.activitySpinner.hidden, false);
  assert.equal(original.activityElapsed.textContent, "Elapsed: 0m 3s");
  assert.equal(original.cancelButton.disabled, false);
  now = 2000;
  original.tick();
  assert.equal(original.activityElapsed.textContent, "Elapsed: 0m 5s");

  const reloaded = browser();
  vm.runInContext(restore, reloaded);
  assert.equal(reloaded.cancelButton.disabled, false);
  assert.equal(reloaded.submitButton.disabled, true);
  await reloaded.cancelButton.click();
  assert.equal(cancelled, "original-id");
  await vm.runInContext("pollProgress(activeRequest)", reloaded);
  assert.equal(reloaded.submitButton.disabled, false);
  assert.equal(reloaded.cancelButton.disabled, true);
  assert.equal(reloaded.activitySpinner.hidden, true);
  assert.equal(reloaded.activityElapsed.hidden, true);
  assert.equal(values.size, 0);
  assert.match(reloaded.statusNode.textContent, /no longer active/);

  now = 0;
  const pending = browser();
  vm.runInContext('startTracking({id:"pending-id", cancelling:false, detached:false, isProcessing:true})', pending);
  assert.equal(pending.activityElapsed.textContent, "Elapsed: 0m 0s");
  assert.equal(pending.activityElapsed.hidden, false);
  now = 65000;
  pending.tick();
  assert.equal(pending.activityElapsed.textContent, "Elapsed: 1m 5s");
  active = true;
  const beforeRefresh = optionsRefreshes;
  await vm.runInContext("pollProgress(activeRequest)", pending);
  assert.ok(optionsRefreshes > beforeRefresh, "processing progress must refresh document badges and the archive summary");
  assert.equal(pending.activityElapsed.textContent, "Elapsed: 1m 5s");
  vm.runInContext("activeRequest.cancelling = true", pending);
  now = 67000;
  await vm.runInContext("pollProgress(activeRequest)", pending);
  assert.equal(pending.activityElapsed.textContent, "Elapsed: 1m 7s");
  assert.equal(pending.cancelButton.disabled, false);
  assert.equal(values.get("archive-it-active-request"), "pending-id");
  vm.runInContext("finishTracking(activeRequest)", pending);
  assert.ok(pending.guidedControls.every(button => !button.disabled));
  assert.equal(pending.activityElapsed.hidden, true);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    node = shutil.which("node")
    assert node is not None
    result = subprocess.run(
        [node, "-e", script], input=PAGE, capture_output=True,
        text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_http_cancel_interrupts_visual_model_and_releases_query(tmp_path, monkeypatch):
    source = tmp_path / "page.png"
    Image.new("RGB", (20, 20), "white").save(source)
    monkeypatch.setattr(document_library, "safely_extract", lambda *_: Extraction([], [], "complete", False))
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    identifier = library.ingest(source)
    started, stopped = threading.Event(), threading.Event()

    async def stalled(**kwargs):
        started.set()
        try:
            await asyncio.sleep(10)
        finally:
            stopped.set()

    client = Mock(chat=AsyncMock(side_effect=stalled), close=AsyncMock())
    monkeypatch.setattr(document_vision, "AsyncClient", lambda **kwargs: client)
    monkeypatch.setattr(document_vision_benchmark, "qualified_model", lambda _: ("gemma3:4b", 7))
    server = LocalHTTPServer(0, DocumentWebApp(library))
    version_id = library.snapshots([identifier])[0].version_id
    server.app.processing.publish(identifier, version_id, index_profile(document_web.EMBEDDING_MODEL), None, [],
                                  visual_ready=True)
    server.app.processing.save_page(version_id, 1, source.read_bytes())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    address = f"http://127.0.0.1:{server.server_port}"
    headers = {"Origin": address, "Content-Type": "application/json", "X-Archive-It-Request": "1"}
    request_id = str(uuid4())
    query = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    control = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        payload = request_payload([identifier], action="visual_review", pages=[1])
        query.request("POST", "/api/query", json.dumps(payload),
                      {**headers, "X-Archive-It-Request-Id": request_id})
        assert started.wait(3)
        control.request("POST", "/api/cancel", json.dumps({"request_id": request_id}), headers)
        response = control.getresponse()
        assert response.status == 200
        response.read()
        response = query.getresponse()
        assert response.status == 409
        assert json.loads(response.read())["cancelled"] is True
        assert stopped.is_set()
        client.close.assert_awaited_once()
        control.request("POST", "/api/query", json.dumps({"invalid": True}), headers)
        response = control.getresponse()
        assert response.status == 400
        response.read()
    finally:
        query.close()
        control.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
