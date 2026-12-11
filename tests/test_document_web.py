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
from document_search import AnswerResult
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
        "ask", "search", "summarize", "compare", "index", "prepare", "visual_review",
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
    for identifier in ("action", "model", "format", "pages", "question", "submit",
                       "reset-fields", "process-all", "process-selected"):
        assert "shared-controls" in parser.ancestors[identifier]
        assert "query-form" in parser.ancestors[identifier]
    assert "shared-controls" not in parser.ancestors["selected-list"]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed for browser JavaScript tests")
def test_navigation_preserves_scope_and_per_workspace_action():
    script = r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
const page = require("node:fs").readFileSync(0, "utf8");
const navigation = page.slice(page.indexOf("const pageActions ="),
                              page.indexOf("function addText("));
const pages = ["documents", "import", "processing", "ask", "synthesis", "visual"];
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
  value: "ask", options: ["ask", "search", "summarize", "compare", "index", "prepare", "visual_review"]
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
assert.deepEqual(actionNode.options.filter(option => !option.disabled).map(option => option.value), ["index", "prepare"]);
vm.runInContext('navigate("ask", false)', context);
assert.equal(actionNode.value, "search");
assert.equal(slots.ask.child, slots.processing.child);
"""
    node = shutil.which("node")
    assert node is not None
    result = subprocess.run(
        [node, "-e", script], input=PAGE, capture_output=True,
        text=True, timeout=10,
    )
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
    original_version = library.snapshots([identifier])[0].version_id

    refresh = app.execute(request_payload([], action="refresh_folders", question=""))
    assert json.loads(refresh["formatted"])[0]["status"] == "unchanged"
    source.write_text("Revised.")
    refresh = app.execute(request_payload([], action="refresh_folders", question=""))
    assert json.loads(refresh["formatted"])[0]["status"] == "updated"
    assert library.snapshots([identifier])[0].version_id != original_version
    source.write_text("Original.")
    refresh = app.execute(request_payload([], action="refresh_folders", question=""))
    assert json.loads(refresh["formatted"])[0]["status"] == "updated"
    assert library.snapshots([identifier])[0].version_id == original_version

    source.write_bytes(b"\xff")
    refresh = app.execute(request_payload([], action="refresh_folders", question=""))
    assert json.loads(refresh["formatted"])[0]["status"] == "failed"
    assert refresh["coverage"]["failed_refreshes"] == 1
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


def test_import_file_reuses_identity_and_reports_errors(web_context, tmp_path):
    library, _, app, _ = web_context
    source = tmp_path / "import.txt"
    source.write_text("Original.")
    app.execute(request_payload([], action="import_file", file=str(source), question=""))
    document = next(item for item in library.list_documents() if item["source_path"] == str(source))
    original_version = document["current_version"]
    source.write_text("Updated.")
    app.execute(request_payload([], action="import_file", file=str(source), question=""))
    assert library.snapshots([document["id"]])[0].version_id != original_version
    with pytest.raises(DocumentQueryError, match="absolute"):
        app.execute(request_payload([], action="import_file", file="relative.txt", question=""))
    source.write_bytes(b"\xff")
    with pytest.raises(DocumentQueryError, match="Import failed"):
        app.execute(request_payload([], action="import_file", file=str(source), question=""))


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
    assert "previous version was not processed" in by_name["file.txt"]["error"]
    assert by_name["new.txt"]["notes"] == "prepared"
    assert response["coverage"]["failed_refreshes"] == 1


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
    assert docs[identifiers[0]]["processing"] == {
        "index_saved": True, "note_models": ["qwen3.5:4b"],
    }
    assert docs[identifiers[1]]["processing"] == {"index_saved": False, "note_models": []}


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
    assert response["coverage"]["failed_documents"] == 1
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
    result = {"formatted": "Page 1", "coverage": {}, "evidence": [], "warnings": [], "previews": []}
    review = Mock(return_value=result)
    monkeypatch.setattr("document_web.visual_review", review)
    payload = request_payload(identifiers, action="visual_review", pages=[1])
    assert app.execute(payload) == result
    review.assert_called_once_with(app.library, identifiers[0], "What is stated?", [1])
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


def test_visual_page_count_endpoint_uses_stored_pdf_and_reports_errors(tmp_path, monkeypatch):
    source = tmp_path / "pages.pdf"
    with Image.new("RGB", (20, 20), "white") as first, Image.new("RGB", (20, 20), "black") as second:
        first.save(source, format="PDF", save_all=True, append_images=[second])
    monkeypatch.setattr(document_library, "safely_extract", lambda *_: Extraction([], [], "complete", False))
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    identifier = library.ingest(source)
    source.write_bytes(b"changed")
    server = LocalHTTPServer(0, DocumentWebApp(library))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        connection.request("GET", f"/api/visual-pages?document_id={identifier}")
        response = connection.getresponse()
        assert response.status == 200
        assert json.loads(response.read()) == {"page_count": 2, "max_pages": 1000}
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
        assert "reduce_1: 2/8" in json.loads(response.read())["progress"]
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
const fetch = async (url, options) => {
  if (url === "/api/cancel") {
    cancelled = JSON.parse(options.body).request_id;
    active = false;
    return {ok: true, json: async () => ({status: "cancellation_requested"})};
  }
  return active
    ? {ok: true, status: 200, json: async () => ({progress: "working"})}
    : {ok: false, status: 404};
};
function browser() {
  const cancelButton = {
    disabled: true,
    addEventListener: (_, callback) => { cancelButton.click = callback; },
  };
  const context = vm.createContext({
    sessionStorage: storage, fetch, cancelButton,
    submitButton: {disabled: false}, processAllButton: {disabled: false},
    processSelectedButton: {disabled: false}, resetButton: {disabled: false},
    addFolderButton: {disabled: false}, browseFolderButton: {disabled: false}, removeFolderButton: {disabled: false},
    refreshFoldersButton: {disabled: false}, importFileButton: {disabled: false}, loadOptions: async () => {},
    statusNode: {textContent: ""},
    setInterval: () => 1, clearInterval: () => {}, encodeURIComponent,
  });
  vm.runInContext(tracking + cancellation, context);
  return context;
}
(async () => {
  const original = browser();
  vm.runInContext('startTracking({id:"original-id", cancelling:false, detached:true})', original);
  await vm.runInContext("pollProgress(activeRequest)", original);
  assert.match(original.statusNode.textContent, /Reconnected/);
  assert.equal(original.cancelButton.disabled, false);

  const reloaded = browser();
  vm.runInContext(restore, reloaded);
  assert.equal(reloaded.cancelButton.disabled, false);
  assert.equal(reloaded.submitButton.disabled, true);
  await reloaded.cancelButton.click();
  assert.equal(cancelled, "original-id");
  await vm.runInContext("pollProgress(activeRequest)", reloaded);
  assert.equal(reloaded.submitButton.disabled, false);
  assert.equal(reloaded.cancelButton.disabled, true);
  assert.equal(values.size, 0);
  assert.match(reloaded.statusNode.textContent, /no longer active/);

  const pending = browser();
  vm.runInContext('startTracking({id:"pending-id", cancelling:false, detached:false})', pending);
  await vm.runInContext("pollProgress(activeRequest)", pending);
  assert.equal(pending.cancelButton.disabled, false);
  assert.equal(values.get("archive-it-active-request"), "pending-id");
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
