import http.client
import json
import socket
import threading
from unittest.mock import Mock

import pytest

from document_library import DocumentLibrary, DocumentQueryError
from document_search import AnswerResult
from document_web import DocumentWebApp, LocalHTTPServer, RequestHandler, serve
from medical_model import MEDICAL_MODEL, MEDICAL_NOTICE


class FakeSession:
    def __init__(self):
        self.search = Mock()
        self.model = object()
        self.previous_result = None
        self.log_prompt_values = []
        self.search.index.return_value = {"indexed": 1}
        self.search.search.return_value = {"passages": [], "coverage": {"exhaustive": False}}

    def execute(self, question, presentation, *, log_prompts=False):
        self.log_prompt_values.append(log_prompts)
        self.previous_result = AnswerResult(
            f"Answer to: {question}", [], {"exhaustive": False},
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
        log_prompts=True,
    )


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
        assert "#result pre { white-space: pre-wrap; overflow-wrap: anywhere; }" in page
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
