import asyncio
import json
import os
import re
import time
from threading import Event
from unittest.mock import AsyncMock, Mock

import pytest

from chatbot_tech_doc import get_llm
from document_cancellation import RequestCancelled, request_cancellation
from document_library import DocumentLibrary, DocumentQueryError
from document_settings import defaults
from document_prepared import prepare_notes, prepared_sources


@pytest.fixture
def prepared_context(tmp_path, monkeypatch):
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    path = tmp_path / "lease.txt"
    path.write_text("Residents have access to the fitness center. Parking costs $20 per month.")
    identifier = library.ingest(path)
    model = get_llm("qwen3.5:4b")
    monkeypatch.setattr("document_prepared.model_digest", lambda model, name: "digest-" + name)
    monkeypatch.setattr(
        "document_answers.invoke_with_deadline",
        lambda model, prompt, seconds: model.invoke(prompt),
    )
    embedding = Mock()
    embedding.embed_documents.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
    embedding.aembed_documents = AsyncMock(side_effect=lambda texts: [[1.0, 0.0] for _ in texts])
    embedding.embed_query.return_value = [1.0, 0.0]
    search = Mock(profile=json.dumps({"model": "nomic-embed-text"}), embedding=embedding)
    chat = Mock()

    def respond(**kwargs):
        body = kwargs["messages"][-1]["content"].split("Source passages (JSON):\n", 1)[1]
        source = json.loads(body)[0]
        answer = {
            "status": "findings",
            "findings": [{
                "text": "Fitness center access",
                "conditions": "",
                "assessment": "established",
                "uncertainty": "",
                "evidence": [{"label": source["label"], "quote": source["text"]}],
            }],
        }
        return iter([{
            "model": "qwen3.5:4b", "message": {"role": "assistant", "content": json.dumps(answer)},
            "done": True, "done_reason": "stop",
        }])

    chat.side_effect = respond
    monkeypatch.setattr(model._client, "chat", chat)
    return library, identifier, path, model, search, chat


def test_prepared_notes_reuse_versioned_quotes_and_reject_stale_versions(prepared_context):
    library, identifier, path, model, search, chat = prepared_context
    prepared = prepare_notes(library, search, model, [identifier])
    assert prepared["documents"][0]["notes"] == 1
    assert prepared["documents"][0]["reused"] is False
    assert prepared["model_requests"] == 1
    sources = prepared_sources(library, search, model, "fitness", [identifier])
    assert len(sources) == 1
    assert "fitness center" in sources[0]["text"]
    assert sources[0]["version_id"] == prepared["documents"][0]["version_id"]
    assert prepare_notes(library, search, model, [identifier])["documents"][0]["reused"]
    assert chat.call_count == 1
    path.write_text("Residents have access to the swimming pool.")
    library.ingest(path)
    with pytest.raises(DocumentQueryError, match="missing or stale"):
        prepared_sources(library, search, model, "pool", [identifier])


def test_preparation_budget_converts_context_tokens_to_a_byte_ceiling():
    from document_prepared import _prompt_budget

    config = defaults()
    model = get_llm("qwen3.5:4b", processing_config=config, task="preparation")

    assert _prompt_budget(model, config) == 5632


def test_preparation_splits_a_single_passage_after_repeated_truncation(
    prepared_context, monkeypatch,
):
    library, identifier, _, model, search, _ = prepared_context
    text = "Monthly rent is $1200. " + ("Additional obligation details apply. " * 8)
    record = {
        "label": 1, "document_id": identifier, "version_id": library.snapshots([identifier])[0].version_id,
        "segment": 1, "location": {"page": 1, "char_start": 0, "char_end": len(text)},
        "text": text,
    }
    monkeypatch.setattr("document_prepared.records_for", lambda snapshots, **kwargs: [record])

    def respond(**kwargs):
        source = json.loads(kwargs["messages"][-1]["content"].split("Source passages (JSON):\n", 1)[1])[0]
        if len(source["text"]) > 120:
            return iter([{
                "model": "qwen3.5:4b",
                "message": {"role": "assistant", "content": "{"},
                "done": True, "done_reason": "length",
            }])
        answer = {
            "status": "findings",
            "findings": [{
                "text": "Lease obligation", "conditions": "",
                "assessment": "established", "uncertainty": "",
                "evidence": [{"label": source["label"], "quote": source["text"]}],
            }],
        }
        return iter([{
            "model": "qwen3.5:4b",
            "message": {"role": "assistant", "content": json.dumps(answer)},
            "done": True, "done_reason": "stop",
        }])

    monkeypatch.setattr(model._client, "chat", Mock(side_effect=respond))

    result = prepare_notes(library, search, model, [identifier])

    assert result["documents"][0]["notes"] >= 2
    assert result["model_requests"] >= 4
    sources = prepared_sources(library, search, model, "rent", [identifier])
    assert sources


def test_preparation_resumes_validated_batches_after_a_later_request_times_out(
    prepared_context, monkeypatch,
):
    library, identifier, _, model, search, _ = prepared_context
    snapshot = library.snapshots([identifier])[0]
    records = [
        {
            "label": 1, "document_id": identifier, "version_id": snapshot.version_id,
            "segment": 1, "location": {"page": 1, "char_start": 0, "char_end": 27},
            "text": "Parking costs $20 per month.",
        },
        {
            "label": 2, "document_id": identifier, "version_id": snapshot.version_id,
            "segment": 1, "location": {"page": 1, "char_start": 28, "char_end": 54},
            "text": "Pets require written consent.",
        },
    ]
    monkeypatch.setattr("document_prepared.records_for", lambda snapshots, **kwargs: records)
    monkeypatch.setattr("document_prepared._batches", lambda records, **kwargs: [[item] for item in records])
    calls = 0

    def respond(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise TimeoutError("simulated request timeout")
        source = json.loads(kwargs["messages"][-1]["content"].split("Source passages (JSON):\n", 1)[1])[0]
        payload = {
            "status": "findings",
            "findings": [{
                "text": "Parking cost" if source["label"] == 1 else "Pet requirement",
                "conditions": "", "assessment": "established", "uncertainty": "",
                "evidence": [{"label": source["label"], "quote": source["text"]}],
            }],
        }
        return iter([{
            "model": "qwen3.5:4b",
            "message": {"role": "assistant", "content": json.dumps(payload)},
            "done": True, "done_reason": "stop",
        }])

    model._client.chat = Mock(side_effect=respond)
    with pytest.raises(DocumentQueryError, match="time budget"):
        prepare_notes(library, search, model, [identifier])

    with library.connect() as connection:
        assert connection.execute("SELECT COUNT(*) FROM synthesis_checkpoints").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM prepared_notes").fetchone()[0] == 0

    result = prepare_notes(library, search, model, [identifier])

    assert result["documents"][0]["notes"] == 2
    assert calls == 3
    assert prepared_sources(library, search, model, "parking pets", [identifier])


def test_bulk_processing_reuses_both_stages_and_processes_new_versions(prepared_context):
    from langchain_core.runnables import RunnableLambda
    from document_query import QuerySession
    from document_search import DocumentSearch
    from document_web import DocumentWebApp

    library, identifier, path, model, fake_search, chat = prepared_context
    engine = DocumentSearch(library, fake_search.embedding, "nomic-embed-text")
    session = QuerySession(engine, RunnableLambda(lambda value: value), model, [identifier])
    app = DocumentWebApp(library, lambda ids, name: session)
    payload = {
        "document_ids": [], "action": "process_all", "model": "qwen3.5:4b",
        "presentation": "prose", "question": "", "max_seconds": 120,
    }
    first = json.loads(app.execute(payload)["formatted"])["documents"][0]
    assert (first["index"], first["notes"]) == ("indexed", "prepared")
    second = json.loads(app.execute(payload)["formatted"])["documents"][0]
    assert (second["index"], second["notes"]) == ("reused", "reused")
    assert chat.call_count == 1
    assert fake_search.embedding.embed_documents.call_count == 1
    assert fake_search.embedding.aembed_documents.await_count == 1
    path.write_text("Residents have access to the swimming pool.")
    assert library.ingest(path) == identifier
    third = json.loads(app.execute(payload)["formatted"])["documents"][0]
    assert (third["index"], third["notes"]) == ("indexed", "prepared")
    assert chat.call_count == 2


def test_prepared_notes_reject_modified_support_and_model_digest(prepared_context, monkeypatch):
    library, identifier, _, model, search, _ = prepared_context
    prepare_notes(library, search, model, [identifier])
    with library.connect() as connection:
        batches = connection.execute("SELECT batches FROM prepared_notes").fetchone()[0]
        values = json.loads(batches)
        decoded = json.loads(values[0])
        decoded["findings"][0]["evidence"][0]["quote"] = "invented quote"
        values[0] = json.dumps(decoded)
        connection.execute("UPDATE prepared_notes SET batches=?", (json.dumps(values),))
    with pytest.raises(DocumentQueryError, match="invalid"):
        prepared_sources(library, search, model, "fitness", [identifier])
    monkeypatch.setattr("document_prepared.model_digest", lambda model, name: "changed-" + name)
    with pytest.raises(DocumentQueryError, match="missing or stale"):
        prepared_sources(library, search, model, "fitness", [identifier])


@pytest.mark.parametrize("vectors", ["{", '[[1, "invalid"]]', '[[1, 0], [1]]'])
def test_corrupt_vectors_are_rejected_and_reprepared(prepared_context, vectors):
    library, identifier, _, model, search, chat = prepared_context
    prepare_notes(library, search, model, [identifier])
    with library.connect() as connection:
        connection.execute("UPDATE prepared_notes SET vectors=?", (vectors,))
    with pytest.raises(DocumentQueryError, match="vectors are invalid"):
        prepared_sources(library, search, model, "fitness", [identifier])
    repaired = prepare_notes(library, search, model, [identifier])
    assert repaired["documents"][0]["reused"] is False
    assert chat.call_count == 1
    assert prepared_sources(library, search, model, "fitness", [identifier])


def test_no_publication_if_source_changes_during_embedding(prepared_context):
    library, identifier, path, model, search, _ = prepared_context

    def change_source(texts):
        path.write_text("A revised document.")
        library.ingest(path)
        return [[1.0, 0.0] for _ in texts]

    search.embedding.aembed_documents.side_effect = change_source
    with pytest.raises(DocumentQueryError, match="changed during preparation"):
        prepare_notes(library, search, model, [identifier])
    with library.connect() as connection:
        assert connection.execute("SELECT COUNT(*) FROM prepared_notes").fetchone()[0] == 0


def test_incompatible_query_embedding_dimension_fails(prepared_context):
    library, identifier, _, model, search, _ = prepared_context
    prepare_notes(library, search, model, [identifier])
    search.embedding.embed_query.return_value = [1.0, 0.0, 0.0]
    with pytest.raises(DocumentQueryError, match="dimensions"):
        prepared_sources(library, search, model, "fitness", [identifier])


def test_embedding_deadline_preserves_checkpoints_for_resume(prepared_context):
    library, identifier, _, model, search, chat = prepared_context

    async def slow_embedding(texts):
        await asyncio.sleep(1)
        return [[1.0, 0.0] for _ in texts]

    search.embedding.aembed_documents.side_effect = slow_embedding
    with pytest.raises(DocumentQueryError, match="budget reached during embedding"):
        prepare_notes(library, search, model, [identifier], max_seconds=0.1)
    with library.connect() as connection:
        assert connection.execute("SELECT COUNT(*) FROM prepared_notes").fetchone()[0] == 0
    search.embedding.aembed_documents.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
    result = prepare_notes(library, search, model, [identifier])
    assert result["documents"][0]["reused"] is False
    assert chat.call_count == 1


def test_cancellation_during_embedding_does_not_publish(prepared_context):
    library, identifier, _, model, search, _ = prepared_context
    event = Event()

    async def cancel_embedding(texts):
        event.set()
        await asyncio.sleep(1)
        return [[1.0, 0.0] for _ in texts]

    search.embedding.aembed_documents.side_effect = cancel_embedding
    token = request_cancellation.set(event)
    try:
        with pytest.raises(RequestCancelled):
            prepare_notes(library, search, model, [identifier])
    finally:
        request_cancellation.reset(token)
    with library.connect() as connection:
        assert connection.execute("SELECT COUNT(*) FROM prepared_notes").fetchone()[0] == 0


@pytest.mark.skipif(
    not os.environ.get("PREPARED_NOTES_LIVE_MODEL"),
    reason="Set PREPARED_NOTES_LIVE_MODEL to evaluate an installed local model",
)
def test_live_prepared_notes_held_out_cases(tmp_path):
    from chatbot_tech_doc import get_embeddings
    from document_search import DocumentSearch

    cases = [
        ("The pool is open from 8 a.m. until 9 p.m.", "When is the pool open?",
         ("8", "9"), "pool is open"),
        ("Reserved parking costs $20 per month.", "What does reserved parking cost?",
         ("20", "month"), "parking costs"),
        ("Pets are permitted only with written permission.", "When are pets permitted?",
         ("written", "permission"), "written permission"),
        ("The security deposit is $500.", "What is the security deposit?",
         ("500",), "security deposit"),
        ("A resident must give 30 days' written notice to cancel.", "What notice is required to cancel?",
         ("30", "written"), "30 days"),
        ("The gym is closed on Sundays.", "On which day is the gym closed?",
         ("sunday",), "closed on Sundays"),
        ("The initial term is six months.", "How long is the initial term?",
         ("six", "month"), "six months"),
        ("Bicycles may be stored in the garage only, not the lobby.", "Where may bicycles be stored?",
         ("garage",), "garage only"),
        ("The pool is closed when lightning is present.", "Under what condition is the pool closed?",
         ("lightning",), "lightning"),
        ("The tenant pays for electricity, but the owner pays for water.", "Who pays for electricity?",
         ("tenant", "electric"), "tenant pays for electricity"),
        ("Pets are permitted with written consent except in the pool area.", "Where are pets not permitted?",
         ("pool",), "except in the pool area"),
        ("Parking costs $20 in the lease and $30 in the addendum. Which amount takes precedence is unspecified.",
         "What parking charges are stated and which takes precedence?", ("20", "30"), "precedence is unspecified"),
        ("The pool opens at 8 a.m. on weekdays.", "What is the gym's closing time?",
         ("insufficient evidence", "not proof of absence"), None),
    ]
    library = DocumentLibrary(tmp_path / "live.sqlite3")
    identifiers = []
    for index, (text, _, _, _) in enumerate(cases):
        source = tmp_path / f"case-{index}.txt"
        source.write_text(text)
        identifiers.append(library.ingest(source))
    search = DocumentSearch(library, get_embeddings(), "nomic-embed-text")
    search.index(identifiers)
    model = get_llm(os.environ["PREPARED_NOTES_LIVE_MODEL"])
    results = {"prepared": [], "baseline": []}
    preparation_seconds = 0.0
    for identifier, (_, question, expected, supporting_text) in zip(identifiers, cases):
        started = time.monotonic()
        try:
            prepare_notes(library, search, model, [identifier], max_seconds=120)
            preparation_error = None
        except DocumentQueryError as error:
            preparation_error = str(error)
        preparation_seconds += time.monotonic() - started
        for mode in ("baseline", "prepared"):
            started = time.monotonic()
            try:
                if mode == "prepared":
                    if preparation_error:
                        raise DocumentQueryError(preparation_error)
                    sources = prepared_sources(library, search, model, question, [identifier])
                    result = search.answer(question, model, [identifier], prepared_sources=sources)
                else:
                    result = search.answer(question, model, [identifier])
                text = result.answer.casefold()
                citations = {int(label) for label in re.findall(r"\[(\d+)\]", result.answer)}
                supported = (not citations if supporting_text is None else any(
                    record["label"] in citations and supporting_text.casefold() in record["text"].casefold()
                    for record in result.evidence
                ))
                correct = supported and all(term in text for term in expected)
                if supporting_text == "precedence is unspecified":
                    correct = correct and any(
                        phrase in text for phrase in ("unspecified", "not specified", "not stated", "unclear")
                    )
                error = None
            except DocumentQueryError as failure:
                correct, supported, error = False, False, str(failure)
            results[mode].append({
                "correct": correct, "cited_source": supported,
                "seconds": round(time.monotonic() - started, 2), "error": error,
            })
    print(json.dumps({"protocol": "synthetic-held-out-v1", "preparation_seconds": round(preparation_seconds, 2),
                      "cases": results}, indent=2))
    assert sum(case["correct"] for case in results["prepared"]) / len(cases) >= 0.7
