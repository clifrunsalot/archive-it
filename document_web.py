"""Local browser UI for searching and asking questions about personal documents."""

import json
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

import httpx
from ollama import ResponseError

from app_logging import LOGGER
from chatbot_tech_doc import (
    CHAT_MODEL, EMBEDDING_MODEL, REWRITE_MODEL, get_embeddings, get_llm,
)
from document_library import DocumentLibrary, DocumentQueryError
from document_query import QuerySession, get_planner, render_answer
from document_search import AnswerResult, DocumentSearch
from document_synthesis import synthesize
from medical_model import MEDICAL_MODEL, MEDICAL_NOTICE

MAX_REQUEST_BYTES = 32768
MODELS = (CHAT_MODEL, REWRITE_MODEL, MEDICAL_MODEL)
ACTIONS = ("ask", "search", "summarize", "compare", "index")
FORMATS = ("prose", "list", "ascii_table", "csv")

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Archive It — Document questions</title>
<style>
:root { color-scheme: light dark; font: 16px/1.5 system-ui, sans-serif; }
body { margin: 0 auto; max-width: 980px; padding: 2rem 1rem; }
h1 { margin-bottom: .25rem; }
.note { color: #707070; margin-top: 0; }
form { display: grid; gap: 1rem; }
.row { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; }
label { display: grid; gap: .35rem; font-weight: 600; }
.checkbox-label { display: flex; align-items: flex-start; }
.checkbox-label input { margin: .4rem .5rem 0 0; }
select, textarea, button { font: inherit; padding: .65rem; }
select[multiple] { min-height: 9rem; }
textarea { min-height: 6rem; resize: vertical; }
button { justify-self: start; cursor: pointer; }
#status { min-height: 1.5rem; }
#result { white-space: pre-wrap; overflow-wrap: anywhere; border-top: 1px solid #8888;
  padding-top: 1rem; }
#result pre { white-space: pre-wrap; overflow-wrap: anywhere; }
.turn { border: 1px solid #8888; border-radius: .35rem; margin: 1rem 0; padding: 1rem; }
.source { border-left: 3px solid #8888; margin: .75rem 0; padding-left: .75rem; }
.warning { color: #9a5700; }
@media (prefers-color-scheme: dark) { .warning { color: #ffcb77; } }
</style>
</head>
<body>
<h1>Archive It</h1>
<p class="note">Local document search and questions. Verify important results against the source.</p>
<form id="query-form">
  <label for="documents">Documents <span class="note">Use Ctrl/Command to select multiple.</span>
    <select id="documents" name="document_ids" multiple required></select>
  </label>
  <div class="row">
    <label for="action">Action
      <select id="action" name="action">
        <option value="ask">Ask a question</option>
        <option value="search">Search passages</option>
        <option value="summarize">Summarize selected documents</option>
        <option value="compare">Compare selected documents</option>
        <option value="index">Index selected documents</option>
      </select>
    </label>
    <label for="model">Answer model
      <select id="model" name="model"></select>
    </label>
    <label for="format">Answer format
      <select id="format" name="presentation">
        <option value="prose">Prose</option>
        <option value="list">List</option>
        <option value="ascii_table">ASCII table</option>
        <option value="csv">CSV</option>
      </select>
    </label>
  </div>
  <p id="medical-notice" class="warning" hidden></p>
  <label for="question">Question or request
    <textarea id="question" name="question" maxlength="2000"
      placeholder="Ask something about the selected document(s)..."></textarea>
  </label>
  <label class="checkbox-label" for="log-prompts">
    <input id="log-prompts" name="log_prompts" type="checkbox">
    <span>Log model request and response JSON for this query
      <span class="note">Includes your question, document excerpts, and model responses in the application log.</span>
    </span>
  </label>
  <button id="submit" type="submit">Run</button>
</form>
<p id="status" role="status" aria-live="polite"></p>
<section id="result" aria-live="polite"></section>
<script>
"use strict";
const form = document.querySelector("#query-form");
const statusNode = document.querySelector("#status");
const resultNode = document.querySelector("#result");
const submitButton = document.querySelector("#submit");
const documentsNode = document.querySelector("#documents");
const actionNode = document.querySelector("#action");
const questionNode = document.querySelector("#question");
const modelNode = document.querySelector("#model");
const formatNode = document.querySelector("#format");
const medicalNoticeNode = document.querySelector("#medical-notice");
const logPromptsNode = document.querySelector("#log-prompts");

modelNode.addEventListener("change", () => {
  medicalNoticeNode.hidden = modelNode.value !== medicalNoticeNode.dataset.model;
});

function updateQuestionRequirement() {
  questionNode.required = actionNode.value !== "index";
  questionNode.disabled = actionNode.value === "index";
  modelNode.disabled = actionNode.value === "search" || actionNode.value === "index";
  formatNode.disabled = actionNode.value === "index";
  const promptLoggingSupported = ["ask", "summarize", "compare"].includes(actionNode.value);
  logPromptsNode.disabled = !promptLoggingSupported;
  logPromptsNode.parentElement.hidden = !promptLoggingSupported;
  if (!promptLoggingSupported) logPromptsNode.checked = false;
}
actionNode.addEventListener("change", updateQuestionRequirement);
updateQuestionRequirement();

function addText(parent, tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  parent.append(node);
  return node;
}

async function loadOptions() {
  statusNode.textContent = "Loading documents...";
  const response = await fetch("/api/options", {headers: {"Accept": "application/json"}});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Could not load document options.");
  medicalNoticeNode.textContent = data.medical_notice;
  medicalNoticeNode.dataset.model = data.medical_model;
  for (const documentEntry of data.documents) {
    const option = document.createElement("option");
    option.value = documentEntry.id;
    const reviewNote = documentEntry.quality && documentEntry.quality.issues.length
      ? " · review needed" : "";
    option.textContent = `${documentEntry.filename} — ${documentEntry.extraction_status}${reviewNote}`;
    option.disabled = !documentEntry.available;
    documentsNode.append(option);
  }
  for (const model of data.models) {
    const option = document.createElement("option");
    option.value = model;
    option.textContent = model;
    modelNode.append(option);
  }
  if (data.documents.some(item => item.available)) {
    const first = [...documentsNode.options].find(item => !item.disabled);
    first.selected = true;
  }
  if (data.documents.length === 0) {
    addText(resultNode, "p", "No documents yet. Ingest documents with the CLI first.");
  }
  statusNode.textContent = "";
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  statusNode.textContent = "Working locally...";
  submitButton.disabled = true;
  const payload = {
    document_ids: [...documentsNode.selectedOptions].map(option => option.value),
    action: document.querySelector("#action").value,
    model: document.querySelector("#model").value,
    presentation: document.querySelector("#format").value,
    question: document.querySelector("#question").value,
    log_prompts: logPromptsNode.checked
  };
  logPromptsNode.checked = false;
  if (payload.action !== "index" && !payload.question.trim()) {
    statusNode.textContent = "Enter a question or request.";
    submitButton.disabled = false;
    return;
  }
  resultNode.replaceChildren();
  try {
    const response = await fetch("/api/query", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-Archive-It-Request": "1"
      },
      body: JSON.stringify(payload)
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "The request failed.");
    const turn = document.createElement("article");
    turn.className = "turn";
    addText(turn, "h2", payload.question.trim() || "Index selected documents");
    addText(turn, "p", `${payload.action} · ${payload.model}`);
    addText(turn, "pre", data.formatted);
    if (data.warnings.length) {
      addText(turn, "p", data.warnings.join("\\n"), "warning");
    }
    if (data.evidence.length) {
      addText(turn, "h3", "Evidence sources");
      for (const source of data.evidence) addText(turn, "p", source, "source");
    }
    addText(turn, "details", "");
    const details = turn.lastElementChild;
    addText(details, "summary", "Coverage details");
    addText(details, "pre", JSON.stringify(data.coverage, null, 2));
    resultNode.replaceChildren(turn);
    statusNode.textContent = "Complete. Ask another question whenever you are ready.";
  } catch (error) {
    statusNode.textContent = error instanceof Error ? error.message : "The request failed.";
  } finally {
    submitButton.disabled = false;
  }
});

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
        for entry in self.library.list_documents():
            quality = entry["quality"]
            documents.append({
                "id": entry["id"],
                "filename": Path(entry["source_path"]).name,
                "extraction_status": quality["status"] if quality else "unavailable",
                "available": entry["current_version"] is not None,
                "quality": quality,
            })
        return {
            "documents": documents, "models": list(MODELS),
            "medical_model": MEDICAL_MODEL, "medical_notice": MEDICAL_NOTICE,
        }

    def execute(self, payload: object) -> dict:
        required_fields = {"document_ids", "action", "model", "presentation", "question"}
        if (not isinstance(payload, dict)
                or not required_fields <= payload.keys()
                or payload.keys() - required_fields - {"log_prompts"}):
            raise DocumentQueryError("Request must contain document_ids, action, model, presentation, and question.")
        document_ids = payload["document_ids"]
        action = payload["action"]
        model = payload["model"]
        presentation = payload["presentation"]
        question = payload["question"]
        log_prompts = payload.get("log_prompts", False)
        if type(log_prompts) is not bool:
            raise DocumentQueryError("log_prompts must be true or false.")
        if (not isinstance(document_ids, list) or not document_ids
                or len(document_ids) > 100
                or any(not isinstance(identifier, str) for identifier in document_ids)
                or len(set(document_ids)) != len(document_ids)):
            raise DocumentQueryError("Select one or more distinct documents.")
        if action not in ACTIONS:
            raise DocumentQueryError("Choose a supported action.")
        if model not in MODELS:
            raise DocumentQueryError("Choose an available answer model.")
        if presentation not in FORMATS:
            raise DocumentQueryError("Choose a supported answer format.")
        if (not isinstance(question, str) or len(question) > 2000
                or (action != "index" and not question.strip())):
            raise DocumentQueryError("Enter a question or request of at most 2000 characters.")
        if action == "compare" and len(document_ids) < 2:
            raise DocumentQueryError("Choose at least two documents to compare.")

        available = {item["id"]: item for item in self.library.list_documents()
                     if item["current_version"] is not None}
        if any(identifier not in available for identifier in document_ids):
            raise DocumentQueryError("A selected document is unavailable. Reload the page and select again.")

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

        if action == "search":
            found = session.search.search(question, document_ids)
            result = AnswerResult(
                "Retrieved passages (search output, not a generated answer).",
                [dict(record, label=index)
                 for index, record in enumerate(found["passages"], 1)],
                found["coverage"],
            )
        elif action in ("summarize", "compare"):
            result = synthesize(
                self.library, session.model, action, question, document_ids,
                log_prompts=log_prompts,
            )
        else:
            formatted = session.execute(
                question, presentation, log_prompts=log_prompts,
            )
            result = session.previous_result
            if result is None:
                return {
                    "formatted": formatted, "evidence": [], "coverage": {},
                    "warnings": [],
                }

        warnings = []
        for document in result.coverage.get("documents", []):
            quality = document.get("quality") or {}
            if quality.get("status") != "complete" or quality.get("issues"):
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
            if (quality.get("status") != "complete" or quality.get("issues")):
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
            "connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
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
        if self.path == "/":
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/options":
            self._send_json(200, self.server.app.options())
        else:
            self._send_json(404, {"error": "Not found."})

    def do_POST(self) -> None:
        if self.path != "/api/query":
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
            if not self.server.query_lock.acquire(blocking=False):
                LOGGER.info("Browser query rejected while another query is active")
                self._send_json(409, {
                    "error": "Another query is running. Wait for it to finish, then retry.",
                })
                return
            try:
                result = self.server.app.execute(payload)
            finally:
                self.server.query_lock.release()
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json(400, {"error": "Request must contain valid JSON."})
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
