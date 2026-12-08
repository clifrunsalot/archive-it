import json
import os
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ollama import ListResponse, ResponseError

import medical_model as medical
from chatbot_tech_doc import get_llm
from document_library import DocumentLibrary, DocumentQueryError
from document_query import QuerySession, render_answer
from document_search import AnswerResult, DocumentSearch
from document_synthesis import pack, prompt_for, synthesize


@pytest.fixture
def client(monkeypatch):
    client = Mock()
    client.list.return_value = ListResponse(models=[{
        "model": medical.MEDICAL_MODEL, "digest": medical.MEDICAL_MODEL_DIGEST,
        "size": 3338929527,
    }])
    factory = Mock()
    factory.return_value.__enter__ = Mock(return_value=client)
    factory.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(medical, "Client", factory)
    return client, factory


def test_installed_model_is_pinned_and_no_download_occurs(client):
    service, factory = client
    info = medical.ensure_medical_model()
    assert info["digest"] == medical.MEDICAL_MODEL_DIGEST
    service.pull.assert_not_called()
    factory.assert_called_once_with(
        host="http://127.0.0.1:11434", timeout=600, trust_env=False,
    )


def test_download_requires_explicit_terms_acceptance(client):
    _, factory = client
    with pytest.raises(DocumentQueryError, match="--accept-terms"):
        medical.ensure_medical_model(download=True)
    factory.assert_not_called()


def test_missing_model_does_not_download_during_query(client):
    service, _ = client
    service.list.return_value = ListResponse(models=[])
    with pytest.raises(DocumentQueryError, match="not installed locally"):
        get_llm(medical.MEDICAL_MODEL)
    service.pull.assert_not_called()


def test_explicit_download_verifies_digest_after_pull(client):
    service, _ = client
    installed = service.list.return_value
    service.list.side_effect = [ListResponse(models=[]), installed]
    assert medical.ensure_medical_model(
        download=True, accept_terms=True,
    )["model"] == medical.MEDICAL_MODEL
    service.pull.assert_called_once_with(medical.MEDICAL_MODEL, stream=False)


def test_changed_artifact_is_rejected_not_replaced(client):
    service, _ = client
    service.list.return_value = ListResponse(models=[{
        "model": medical.MEDICAL_MODEL, "digest": "changed",
    }])
    with pytest.raises(DocumentQueryError, match="digest does not match"):
        medical.ensure_medical_model(download=True, accept_terms=True)
    service.pull.assert_not_called()


def test_download_service_error_is_not_hidden(client):
    service, _ = client
    service.list.return_value = ListResponse(models=[])
    service.pull.side_effect = ResponseError("unavailable", status_code=503)
    with pytest.raises(ResponseError):
        medical.ensure_medical_model(download=True, accept_terms=True)


def test_medical_client_is_local_non_reasoning_and_unloads_after_use(client):
    model = get_llm(medical.MEDICAL_MODEL)
    assert isinstance(model, ChatOllama)
    assert model.base_url == "http://127.0.0.1:11434"
    assert model.reasoning is False
    assert model.num_ctx == 8192
    assert model.num_predict == 2048
    assert model.keep_alive == 0
    assert medical.is_medical_model(model.bind(format="json"))


def test_medical_dependencies_must_use_loopback_and_local_weights(client):
    service, _ = client
    service.show.return_value.model_dump.return_value = {}
    planner = ChatOllama(model="qwen3.5:4b", base_url="http://127.0.0.1:11434")
    embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url="http://127.0.0.1:11434")
    medical.verify_local_dependencies(planner, embeddings)
    service.show.return_value.model_dump.return_value = {"remote_host": "https://ollama.com"}
    with pytest.raises(DocumentQueryError, match="cloud-backed"):
        medical.verify_local_dependencies(planner)
    service.show.reset_mock()
    remote = planner.model_copy(update={"base_url": "https://example.com"})
    with pytest.raises(DocumentQueryError, match="loopback"):
        medical.verify_local_dependencies(remote)
    service.show.assert_not_called()
    with pytest.raises(DocumentQueryError, match="local Ollama clients"):
        medical.verify_local_dependencies(object())


@pytest.fixture
def lab(tmp_path):
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    path = tmp_path / "synthetic-lab.txt"
    path.write_text(
        "SYNTHETIC LAB REPORT. Collection date: 2026-10-01.\n"
        "Hemoglobin: 13.5 g/dL. Reference range: 12.0-16.0 g/dL. Flag: none reported.\n"
        "Glucose: 105 mg/dL. Reference range: 70-99 mg/dL. Flag: High.\n"
        "Fasting status: not stated.\n"
    )
    return library, [library.ingest(path)]


def test_medical_summary_guidance_is_counted_in_prompt_budget():
    records = [{"label": i, "text": "x" * 1400} for i in range(1, 8)]
    for batch in pack(records, "summarize", "Describe the lab results", "final", medical=True):
        prompt = prompt_for("summarize", "Describe the lab results", "final", batch, medical=True)
        assert medical.MEDICAL_INSTRUCTIONS in prompt.to_string()
        assert len(prompt.to_string().encode()) <= 6000 - 640
    assert medical.MEDICAL_INSTRUCTIONS not in prompt_for(
        "summarize", "Describe", "final", records[:1],
    ).to_string()


@pytest.mark.parametrize("operation", ["summary", "answer"])
def test_medical_generation_preserves_citations_and_publishes_notice(lab, operation, monkeypatch):
    monkeypatch.setattr(
        "document_answers.invoke_with_deadline",
        lambda model, prompt, seconds: model.invoke(prompt),
    )
    library, ids = lab
    model = ChatOllama(model=medical.MEDICAL_MODEL)
    key = "citations" if operation == "summary" else "support"
    text = "Hemoglobin: 13.5 g/dL; reference range 12.0-16.0 g/dL; no flag reported."
    response = json.dumps({
        "status": "findings", "findings": [{"text": text, key: [1]}],
    })
    chat = Mock(return_value=[{
        "model": medical.MEDICAL_MODEL, "message": {"role": "assistant", "content": response},
        "done": True, "done_reason": "stop",
    }])
    monkeypatch.setattr(model._client, "chat", chat)
    if operation == "summary":
        result = synthesize(library, model, "summarize", "Describe the lab report", ids)
    else:
        search = DocumentSearch(library, Mock(), "synthetic")
        search.search_many = Mock(return_value={
            "passages": [{
                "id": "p1", "document_id": ids[0], "version_id": 1, "segment": 1,
                "source": "synthetic-lab.txt", "source_path": "synthetic-lab.txt",
                "location": {"line_start": 1}, "text": "Hemoglobin: 13.5 g/dL. "
                "Reference range: 12.0-16.0 g/dL. Flag: none reported.",
                "quality": {"status": "complete", "issues": []}, "latest_attempt_status": "complete",
            }], "coverage": {},
        })
        result = search.answer("What is the hemoglobin result?", model, ids)
    assert result.answer == text + " [1]"
    assert result.coverage["medical_review"]
    assert result.coverage["clinical_accuracy_verified"] is False
    assert medical.MEDICAL_NOTICE in result.prose()
    for fmt in ("list", "ascii_table", "csv"):
        assert "Medical review" in render_answer(result, fmt)
    request = chat.call_args.kwargs
    assert medical.MEDICAL_INSTRUCTIONS in request["messages"][0]["content"]
    assert sum(message["role"] == "system" for message in request["messages"]) == 1
    assert request["think"] is False


def test_medical_session_uses_medgemma_for_enumeration_and_never_falls_back(lab, monkeypatch):
    library, ids = lab
    search = Mock()
    search.library = library
    model = ChatOllama(model=medical.MEDICAL_MODEL)
    alternate = ChatOllama(model="qwen3.5:4b")
    session = QuerySession(search, alternate, model, ids, enumeration_model=alternate)
    monkeypatch.setattr("document_query.verify_local_dependencies", Mock())
    assert session.enumeration_model is model
    session.plan = Mock(return_value=Mock(
        clarification=None, filters=[], intent="extract_fact", document_ids=ids,
        presentation="prose", search_question="lab terms",
    ))
    search.answer.side_effect = DocumentQueryError(
        "Focused answer validation failed stage=answer batch=1 reason=invalid_json",
    )
    with pytest.raises(DocumentQueryError, match="validation failed"):
        session.execute("What are the lab terms?")
    assert search.answer.call_count == 1


def test_medical_planning_checks_local_dependencies_before_sending_question(lab, monkeypatch):
    library, ids = lab
    search = Mock()
    search.library = library
    planner = Mock()
    session = QuerySession(
        search, planner, ChatOllama(model=medical.MEDICAL_MODEL), ids,
    )
    guard = Mock(side_effect=DocumentQueryError("Cloud model rejected."))
    monkeypatch.setattr("document_query.verify_local_dependencies", guard)
    with pytest.raises(DocumentQueryError, match="Cloud model rejected"):
        session.plan("Private medical question")
    guard.assert_called_once_with(session.model, planner, search.embedding)
    planner.invoke.assert_not_called()


@pytest.mark.skipif(
    os.environ.get("ARCHIVE_IT_MEDICAL_INTEGRATION") != "1",
    reason="Requires the pinned MedGemma model and local planner/embedding models",
)
def test_real_local_medgemma_browser_lab_workflow(lab):
    from document_web import DocumentWebApp

    library, ids = lab
    app = DocumentWebApp(library)
    payload = {
        "document_ids": ids, "model": medical.MEDICAL_MODEL, "presentation": "prose",
        "action": "index", "question": "",
    }
    app.execute(payload)
    summary = app.execute(dict(
        payload, action="summarize",
        question="Describe both reported lab results, preserving values, units, ranges and flags.",
    ))
    answer = app.execute(dict(
        payload, action="ask",
        question="What is the glucose result, unit, reference range and reported flag?",
    ))
    for result in (summary, answer):
        rendered = result["formatted"].lower()
        for expected in ("105", "mg/dl", "70-99", "high"):
            assert expected in rendered, result["formatted"]
        assert result["evidence"]
        assert result["coverage"]["medical_review"]
        assert result["coverage"]["clinical_accuracy_verified"] is False
        assert medical.MEDICAL_NOTICE in result["formatted"]
    assert "13.5" in summary["formatted"]
    assert "g/dL" in summary["formatted"]
