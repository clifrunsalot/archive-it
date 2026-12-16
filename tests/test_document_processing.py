import http.client
import base64
import json
import threading
from contextlib import closing
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.embeddings import Embeddings
from PIL import Image

import document_library
import document_vision
import document_vision_benchmark
import document_web
from document_cancellation import RequestCancelled
from document_library import DocumentLibrary, DocumentQueryError, Extraction, Segment
from document_processing import DocumentsNotReady
from document_search import AnswerResult, DocumentSearch, index_profile
from document_web import DocumentWebApp, LocalHTTPServer
from web_auth import LocalWebAuth


class LocalEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[1.0, 1.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 1.0]


@pytest.fixture
def repository(tmp_path):
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")

    def session_factory(ids, model):
        session = Mock()
        session.search = DocumentSearch(library, LocalEmbeddings(), document_web.EMBEDDING_MODEL)
        session.model = object()
        session.previous_result = AnswerResult("Prepared answer.", [], {"exhaustive": False})
        session.execute.return_value = "Prepared answer."
        return session

    return DocumentWebApp(library, session_factory)


def payload(ids, action="ask", **changes):
    return {
        "document_ids": ids, "action": action, "model": document_web.REWRITE_MODEL,
        "presentation": "prose", "question": "What is stated?", **changes,
    }


def process(app, ids, **changes):
    return app.execute(payload(ids, "process_selected", question="", include_notes=False, **changes))


def queue(app, path):
    result = app.execute(payload([], "import_file", question="", file=str(path)))
    return result["coverage"]["queued_document"]


def test_import_and_discovery_queue_without_parsing_and_queries_never_prepare(repository, tmp_path, monkeypatch):
    app = repository
    source = tmp_path / "sample.txt"
    source.write_text("A document ready for later processing.")
    extract = Mock(wraps=document_library.safely_extract)
    monkeypatch.setattr(document_library, "safely_extract", extract)
    identifier = queue(app, source)
    assert app.options()["documents"][0]["selectable"] is True
    assert app.options()["documents"][0]["processing"]["state"] == "awaiting_processing"
    extract.assert_not_called()
    with pytest.raises(DocumentsNotReady):
        app.execute(payload([identifier]))
    extract.assert_not_called()

    result = process(app, [identifier])
    assert result["coverage"]["failed_documents"] == 0
    assert app.options()["documents"][0]["processing"]["state"] == "ready"
    assert extract.call_count == 1
    assert process(app, [identifier])["coverage"]["failed_documents"] == 0
    assert extract.call_count == 1
    monkeypatch.setattr(app.library, "ingest", Mock(side_effect=AssertionError("query must not ingest")))
    monkeypatch.setattr(DocumentSearch, "index", Mock(side_effect=AssertionError("query must not index")))
    monkeypatch.setattr(document_web, "prepare_notes", Mock(side_effect=AssertionError("query must not prepare")))
    assert "Prepared answer." in app.execute(payload([identifier]))["formatted"]


def test_changed_and_failed_sources_block_queries_without_discarding_history(repository, tmp_path):
    app = repository
    source = tmp_path / "sample.txt"
    source.write_text("Original.")
    identifier = queue(app, source)
    process(app, [identifier])
    version = app.library.snapshots([identifier])[0].version_id
    source.write_bytes(b"\xff")
    assert queue(app, source) == identifier
    assert app.options()["documents"][0]["processing"]["state"] == "update_pending"
    with pytest.raises(DocumentsNotReady):
        app.execute(payload([identifier]))
    result = process(app, [identifier])
    assert result["coverage"]["failed_documents"] == 1
    assert app.options()["documents"][0]["processing"]["state"] == "failed"
    assert app.library.snapshots([identifier])[0].version_id == version
    with pytest.raises(DocumentsNotReady):
        app.execute(payload([identifier]))
    source.write_text("Repaired source.")
    process(app, [identifier])
    assert app.options()["documents"][0]["processing"]["state"] == "ready"


def test_processing_publishes_limitations_and_recovers_after_restart(repository, tmp_path, monkeypatch):
    source = tmp_path / "sample.txt"
    source.write_text("Original.")
    identifier = queue(repository, source)
    monkeypatch.setattr(document_web, "prepare_notes", Mock(side_effect=DocumentQueryError("Invalid notes.")))
    result = repository.execute(payload([identifier], "process_selected", question=""))
    assert result["coverage"]["failed_documents"] == 1
    status = repository.options()["documents"][0]["processing"]
    assert status["state"] == "ready_with_limitations"
    assert "Invalid notes." in status["limitations"][0]
    assert "Prepared answer." in repository.execute(payload([identifier]))["formatted"]
    repository.processing.state(identifier, "processing", "notes")
    restarted = DocumentWebApp(repository.library, repository.session_factory)
    assert restarted.options()["documents"][0]["processing"]["state"] == "awaiting_processing"
    assert "interrupted" in restarted.options()["documents"][0]["processing"]["error"]


def test_cancellation_and_configuration_changes_do_not_publish_readiness(repository, tmp_path, monkeypatch):
    source = tmp_path / "sample.txt"
    source.write_text("Original.")
    identifier = queue(repository, source)
    monkeypatch.setattr(document_web, "prepare_notes", Mock(side_effect=RequestCancelled("Cancelled.")))
    with pytest.raises(RequestCancelled):
        repository.execute(payload([identifier], "process_selected", question=""))
    assert repository.options()["documents"][0]["processing"]["state"] == "awaiting_processing"
    process(repository, [identifier])
    with pytest.raises(DocumentsNotReady):
        repository.processing.require_ready(repository.library.list_documents(), index_profile("changed-embedding"))


def test_prepared_visual_pages_are_reused_without_rendering_during_queries(repository, tmp_path, monkeypatch):
    source = tmp_path / "sample.pdf"
    with Image.new("RGB", (20, 40), "white") as first, Image.new("RGB", (40, 20), "blue") as second:
        first.save(source, format="PDF", save_all=True, append_images=[second])
    monkeypatch.setattr(document_library, "safely_extract",
                        lambda *_, **__: Extraction([Segment("Prepared OCR text.", {"page": 1})], [], "extracted"))
    identifier = queue(repository, source)
    process(repository, [identifier])
    version = repository.library.snapshots([identifier])[0].version_id
    assert repository.processing.pages(version) == {1, 2}
    monkeypatch.setattr(document_web, "render_pages", Mock(side_effect=AssertionError("must reuse prepared images")))
    process(repository, [identifier])
    monkeypatch.setattr(document_vision, "render_pages", Mock(side_effect=AssertionError("must not render in query")))
    monkeypatch.setattr(document_vision_benchmark, "qualified_model", lambda _, **kwargs: ("gemma3:4b", 7))

    async def review(*args, **kwargs):
        return [{"answer": "Visible page.", "uncertainty": ""}]

    monkeypatch.setattr(document_vision, "review_images", review)
    with closing(repository.library.connect()) as connection, connection:
        connection.execute("CREATE TABLE IF NOT EXISTS processing_vision_qualification "
                           "(id INTEGER PRIMARY KEY,total INTEGER)")
        connection.execute("INSERT INTO processing_vision_qualification VALUES (1,17)")
    result = repository.execute(payload([identifier], "visual_review", pages=[1, 2]))
    assert result["coverage"]["pages_reviewed"] == [1, 2]
    repository.processing.save_page(version, 1, b"cached")
    assert repository.processing.page(version, 1) == b"cached"


@pytest.mark.parametrize("suffix", [".png", ".pdf"])
def test_image_without_ocr_text_is_visual_ready_but_not_text_ready(repository, tmp_path, monkeypatch, suffix):
    source = tmp_path / ("diagram" + suffix)
    Image.new("RGB", (20, 40), "blue").save(source)
    monkeypatch.setattr(document_library, "extract_local",
                        lambda *_, **__: {"pages": [{"text": "", "ocr": True}]})
    identifier = queue(repository, source)
    with pytest.raises(document_library.ExtractionError, match="no_extractable_text"):
        repository.library.ingest(source)
    process(repository, [identifier])
    state = repository.options()["documents"][0]["processing"]
    assert state["state"] == "ready_with_limitations"
    assert state["visual_ready"] and not state["text_ready"]
    assert repository.processing.page_count(state["published_version"]) == 1
    with pytest.raises(DocumentsNotReady):
        repository.execute(payload([identifier]))
    repository.processing.require_ready(repository.library.list_documents(),
                                       repository.current_index_profile(), visual=True)


def test_empty_text_cannot_publish_readiness(repository, tmp_path):
    source = tmp_path / "empty.txt"
    source.write_text("   \n")
    identifier = queue(repository, source)
    result = process(repository, [identifier])
    assert result["coverage"]["failed_documents"] == 1
    assert repository.options()["documents"][0]["processing"]["state"] == "failed"
    with pytest.raises(DocumentsNotReady):
        repository.execute(payload([identifier]))


def test_index_rebuild_invalidates_other_publications(repository, tmp_path):
    identifiers = []
    for name in ("first.txt", "second.txt"):
        source = tmp_path / name
        source.write_text("Indexable text.")
        identifiers.append(queue(repository, source))
    process(repository, identifiers)
    process(repository, identifiers[:1], rebuild_index=True)
    with pytest.raises(DocumentsNotReady):
        repository.execute(payload(identifiers[1:]))
    assert repository.options()["documents"][0]["processing"]["state"] == "ready"


def test_query_rejects_a_version_change_before_publishing_answer(repository, tmp_path):
    source = tmp_path / "sample.txt"
    source.write_text("Original.")
    identifier = queue(repository, source)
    process(repository, [identifier])
    factory = repository.session_factory

    def session_factory(ids, model):
        session = factory(ids, model)

        def execute(*args, **kwargs):
            source.write_text("Changed while answering.")
            repository.library.ingest(source)
            return "Prepared answer."

        session.execute.side_effect = execute
        return session

    repository.session_factory = session_factory
    with pytest.raises(DocumentQueryError, match="versions changed"):
        repository.execute(payload([identifier]))


def test_http_readiness_blocker_is_actionable_without_starting_a_query(repository, tmp_path):
    source = tmp_path / "sample.txt"
    source.write_text("Original.")
    identifier = queue(repository, source)
    password = "synthetic-local-passphrase"
    server = LocalHTTPServer(0, repository, auth=LocalWebAuth.from_password(password))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
        connection.request("POST", "/api/query", json.dumps(payload([identifier])), {
            "Origin": f"http://127.0.0.1:{server.server_port}", "Content-Type": "application/json",
            "X-Archive-It-Request": "1",
            "Authorization": "Basic " + base64.b64encode(
                f"archive:{password}".encode()
            ).decode(),
        })
        response = connection.getresponse()
        result = json.loads(response.read())
        assert response.status == 409
        assert result["outcome"] == "needs_processing"
        assert result["next_action"] == "processing"
        assert result["documents"][0]["document_id"] == identifier
        assert repository._session is None
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_model_roles_report_availability_without_downloading(repository, monkeypatch):
    client = Mock()
    client.list.return_value.models = [
        SimpleNamespace(model="nomic-embed-text:latest"), SimpleNamespace(model=document_web.REWRITE_MODEL),
    ]
    monkeypatch.setattr(document_web, "Client", Mock(return_value=client))
    roles = repository.local_models()["roles"]
    assert next(role for role in roles if role["model"] == document_web.EMBEDDING_MODEL)["status"] == "installed"
    assert next(role for role in roles if role["model"] == document_web.CHAT_MODEL)["status"] == "not installed"
    client.pull.assert_not_called()
    client.close.assert_called_once()


def test_model_check_reports_ollama_connection_failure(repository, monkeypatch):
    client = Mock()
    client.list.side_effect = ConnectionError("Ollama is unavailable")
    monkeypatch.setattr(document_web, "Client", Mock(return_value=client))
    with pytest.raises(DocumentQueryError, match="Start the local Ollama"):
        repository.local_models()
    client.close.assert_called_once()


def test_role_defaults_are_saved_across_restart_and_do_not_download_models(repository, monkeypatch):
    client = Mock()
    monkeypatch.setattr(document_web, "Client", client)
    repository.execute(payload([], "save_model_settings", question="", model=document_web.MEDICAL_MODEL,
                               preparation_model=document_web.CHAT_MODEL))
    restarted = DocumentWebApp(repository.library, repository.session_factory)
    settings = restarted.options()["model_settings"]
    assert settings["answer"] == document_web.MEDICAL_MODEL
    assert settings["preparation"] == document_web.CHAT_MODEL
    with pytest.raises(DocumentQueryError, match="non-medical preparation"):
        restarted.execute(payload([], "save_model_settings", question="", model=document_web.CHAT_MODEL,
                                  preparation_model=document_web.MEDICAL_MODEL))
    assert restarted.model_settings() == settings
    client.assert_not_called()


@pytest.mark.parametrize("swap", [False, True])
def test_automatic_processing_and_answers_use_different_role_models(repository, tmp_path, monkeypatch, swap):
    preparation = document_web.CHAT_MODEL if swap else document_web.REWRITE_MODEL
    answer = document_web.REWRITE_MODEL if swap else document_web.CHAT_MODEL
    repository.save_model_settings(answer, preparation)
    source = tmp_path / "sample.txt"
    source.write_text("Prepared content.")
    identifier = queue(repository, source)
    factory = Mock(wraps=repository.session_factory)
    repository.session_factory = factory
    client = Mock()
    client.list.return_value.models = [
        SimpleNamespace(model=model) for model in
        [document_web.CHAT_MODEL, document_web.REWRITE_MODEL, document_web.EMBEDDING_MODEL + ":latest"]
    ]
    monkeypatch.setattr(document_web, "Client", Mock(return_value=client))
    notes = Mock(side_effect=lambda *_, **__: {"documents": [
        {"version_id": repository.library.snapshots([identifier])[0].version_id, "reused": False},
    ]})
    monkeypatch.setattr(document_web, "prepare_notes", notes)
    result = repository.execute(payload([identifier], "process_selected", question="", model="auto"))
    assert result["coverage"]["failed_documents"] == 0
    assert factory.call_args.args[1] == preparation
    with closing(repository.library.connect()) as connection:
        publication = connection.execute("SELECT note_model FROM web_publications").fetchone()
    assert publication["note_model"] == preparation
    assert "Prepared answer." in repository.execute(payload([identifier], model="auto"))["formatted"]
    assert factory.call_args.args[1] == answer
    client.pull.assert_not_called()


@pytest.mark.parametrize("missing", [document_web.EMBEDDING_MODEL, document_web.REWRITE_MODEL])
def test_automatic_processing_reports_missing_models_without_substituting(repository, tmp_path, monkeypatch, missing):
    source = tmp_path / "sample.txt"
    source.write_text("Prepared content.")
    identifier = queue(repository, source)
    client = Mock()
    client.list.return_value.models = [
        SimpleNamespace(model=model) for model in
        [document_web.EMBEDDING_MODEL, document_web.REWRITE_MODEL] if model != missing
    ]
    monkeypatch.setattr(document_web, "Client", Mock(return_value=client))
    notes = Mock()
    monkeypatch.setattr(document_web, "prepare_notes", notes)
    result = repository.execute(payload([identifier], "process_selected", question="", model="auto"))
    status = repository.options()["documents"][0]["processing"]
    assert result["coverage"]["failed_documents"] == 1
    assert missing in result["formatted"]
    assert "Open Settings" in result["formatted"]
    assert status["state"] == ("failed" if missing == document_web.EMBEDDING_MODEL else "ready_with_limitations")
    notes.assert_not_called()
    client.pull.assert_not_called()


def test_automatic_questions_report_missing_answer_model_without_executing(repository, tmp_path, monkeypatch):
    repository.save_model_settings(document_web.CHAT_MODEL, document_web.REWRITE_MODEL)
    source = tmp_path / "sample.txt"
    source.write_text("Prepared content.")
    identifier = queue(repository, source)
    process(repository, [identifier])
    factory = Mock(wraps=repository.session_factory)
    repository.session_factory = factory
    client = Mock()
    client.list.return_value.models = [
        SimpleNamespace(model=model) for model in [document_web.EMBEDDING_MODEL, document_web.REWRITE_MODEL]
    ]
    monkeypatch.setattr(document_web, "Client", Mock(return_value=client))
    with pytest.raises(DocumentQueryError, match="Missing models: deepseek-r1:8b"):
        repository.execute(payload([identifier], model="auto"))
    factory.assert_not_called()


def test_automatic_visual_only_preparation_needs_no_chat_or_embedding_model(repository, tmp_path, monkeypatch):
    source = tmp_path / "diagram.png"
    Image.new("RGB", (20, 40), "blue").save(source)
    monkeypatch.setattr(document_library, "extract_local",
                        lambda *_, **__: {"pages": [{"text": "", "ocr": True}]})
    client = Mock(side_effect=AssertionError("Visual-only preparation needs no model"))
    monkeypatch.setattr(document_web, "Client", client)
    identifier = queue(repository, source)
    repository.execute(payload([identifier], "process_selected", question="", model="auto"))
    status = repository.options()["documents"][0]["processing"]
    assert status["visual_ready"] and not status["text_ready"]
    client.assert_not_called()


def test_processing_updates_discovery_stamp_for_individually_imported_files(repository, tmp_path):
    source = tmp_path / "sample.txt"
    source.write_text("Original.")
    identifier = queue(repository, source)
    process(repository, [identifier])
    source.write_text("Updated source with new text.")
    process(repository, [identifier])
    queue(repository, source)
    assert repository.options()["documents"][0]["processing"]["state"] == "ready"


def test_completion_timestamp_migrates_without_inventing_history_and_survives_restart(tmp_path):
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    source = tmp_path / "sample.txt"
    source.write_text("Prepared before timestamp tracking.")
    identifier = library.ingest(source)
    version = library.snapshots([identifier])[0].version_id
    profile = index_profile(document_web.EMBEDDING_MODEL)
    with closing(library.connect()) as connection, connection:
        connection.executescript("""
            CREATE TABLE web_processing (
                document_id TEXT PRIMARY KEY, source_stamp TEXT,
                state TEXT NOT NULL, stage TEXT NOT NULL, error TEXT
            );
            CREATE TABLE web_publications (
                version_id INTEGER PRIMARY KEY, index_profile TEXT NOT NULL,
                note_model TEXT, limitations TEXT NOT NULL,
                text_ready INTEGER NOT NULL, visual_ready INTEGER NOT NULL
            );
        """)
        connection.execute("INSERT INTO web_processing VALUES (?, NULL, 'ready', 'published', NULL)", (identifier,))
        connection.execute("INSERT INTO web_publications VALUES (?, ?, NULL, '[]', 1, 0)", (version, profile))
    app = DocumentWebApp(library)
    original = app.options()["documents"][0]["processing"]
    assert original["state"] == "ready" and original["completed_at"] is None
    app.processing.publish(identifier, version, profile, None, [])
    completed = app.options()["documents"][0]["processing"]["completed_at"]
    assert datetime.fromisoformat(completed).utcoffset().total_seconds() == 0
    restarted = DocumentWebApp(DocumentLibrary(library.database))
    assert restarted.options()["documents"][0]["processing"]["completed_at"] == completed
    source.write_text("Changed content after processing.")
    restarted.processing.queue(source)
    updated = restarted.options()["documents"][0]["processing"]
    assert updated["state"] == "update_pending" and updated["completed_at"] == completed
    restarted.processing.state(identifier, "processing", "notes")
    interrupted = DocumentWebApp(library).options()["documents"][0]["processing"]
    assert interrupted["state"] == "awaiting_processing" and interrupted["completed_at"] == completed
