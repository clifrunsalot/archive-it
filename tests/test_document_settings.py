import json
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import document_library
import document_search
import document_vision_benchmark
import document_web
from chatbot_tech_doc import get_llm
from document_library import DocumentLibrary, DocumentQueryError, Extraction, Segment
from document_search import DocumentSearch, make_passages
from document_settings import ProcessingSettings, defaults, validate
from document_structured import analyze
from document_web import DocumentWebApp


class SyntheticEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


def payload(action, ids=None, **extra):
    return {"action": action, "document_ids": ids or [], "model": "auto",
            "presentation": "prose", "question": "", **extra}


@pytest.fixture
def statement(tmp_path):
    source = tmp_path / "statement.txt"
    source.write_text("Opening balance: 0.00\nDate | Description | Debit | Credit | Balance\n"
                      "2025-01-01 | Example A | | 0.10 | 0.10\n"
                      "2025-01-02 | Example B | | 0.20 | 0.30\nClosing balance: 0.30\n")
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    identifier = library.ingest(source)
    def factory(ids, model):
        config = app.settings.read()["config"]
        return SimpleNamespace(search=DocumentSearch(library, SyntheticEmbeddings(),
            config["embedding"]["model"], processing_config=config), model=object())
    app = DocumentWebApp(library, factory)
    app.execute(payload("process_selected", [identifier], model="qwen3.5:4b", include_notes=False))
    return app, identifier


def test_settings_revision_persistence_and_conflict_preserve_originals(statement):
    app, identifier = statement
    before = app.library.snapshots([identifier])[0]
    state = app.settings.read()
    for task in state["config"]["tasks"].values():
        task["repeat_penalty"] = 1
    state["config"]["validation"]["qualification_accuracy"] = 1
    state["config"]["tasks"]["answer"].update(model="custom-example:4b", output=768)
    app.execute(payload("save_processing_settings", settings=state["config"], revision=state["revision"]))
    restarted = DocumentWebApp(app.library, app.session_factory)
    assert restarted.model_settings()["answer"] == "custom-example:4b"
    assert restarted.options()["documents"][0]["processing"]["state"] == "ready_with_limitations"
    assert restarted.library.snapshots([identifier])[0].version_id == before.version_id
    with pytest.raises(DocumentQueryError, match="changed elsewhere"):
        app.settings.save(defaults(), state["revision"])
    assert app.settings.read()["config"]["tasks"]["answer"]["model"] == "custom-example:4b"


def test_preparation_changes_invalidate_readiness_not_stored_evidence(statement):
    app, identifier = statement
    version = app.library.snapshots([identifier])[0].version_id
    state = app.settings.read()
    state["config"]["profiles"]["financial"]["instructions"] += " Keep references."
    app.settings.save(state["config"], state["revision"])
    status = app.options()["documents"][0]["processing"]
    assert status["settings_changed"] and status["state"] == "awaiting_processing"
    assert app.library.snapshots([identifier])[0].version_id == version
    with closing(app.library.connect()) as connection:
        assert connection.execute("SELECT COUNT(*) FROM search_passages").fetchone()[0] > 0
        assert connection.execute("SELECT COUNT(*) FROM prepared_structured").fetchone()[0] == 1


def test_full_review_action_uses_archive_budgets_and_preparation_model(statement, monkeypatch):
    app, identifier = statement
    config = app.settings.read()["config"]
    search = DocumentSearch(
        app.library, SyntheticEmbeddings(), config["embedding"]["model"],
        processing_config=config,
    )
    review_model = object()
    session = SimpleNamespace(
        search=search, model=object(), enumeration_model=review_model,
        select=Mock(),
    )
    app.make_session = lambda ids, model, task="answer": session
    app._session = None
    app._session_key = None
    expected = document_search.AnswerResult("Supported cost [1]", [], {
        "model_generated_matches_may_be_incomplete": True,
    })
    synthesize = Mock(return_value=expected)
    monkeypatch.setattr(document_web, "synthesize", synthesize)

    result = app.execute(payload(
        "enumerate", [identifier], model="qwen3.5:4b",
        question="What costs are mentioned?", max_seconds=90,
    ))

    assert synthesize.call_args.args == (
        app.library, review_model, "enumerate",
        "What costs are mentioned? Include all relevant charges and obligations, including "
        "these configured cost terms: rent, fee, deposit, charge, penalty, utility, utilities, "
        "water, sewer, maintenance, repair, damage, insurance.",
        [identifier],
    )
    assert synthesize.call_args.kwargs == {
        "log_prompts": False, "max_seconds": 90, "max_calls": 80,
        "resume": True, "max_prompt_bytes": 6000, "max_batches": 128,
        "max_documents": 4,
    }
    assert any("model-selected matches may still be incomplete" in warning for warning in result["warnings"])


@pytest.mark.parametrize("section,key,value", [
    ("search", "overlap_chars", 1200), ("ocr", "dpi", 0),
    ("ocr", "threads", True), ("validation", "tolerance", "NaN"),
    ("validation", "currency", "usd"),
    ("preparation", "max_documents", 101),
])
def test_invalid_settings_are_rejected_without_saving(tmp_path, section, key, value):
    store = ProcessingSettings(DocumentLibrary(tmp_path / "catalogue.sqlite3"))
    state = store.read()
    body = defaults()
    body[section][key] = value
    with pytest.raises(DocumentQueryError):
        store.save(body, state["revision"])
    assert store.read() == state


def test_configured_clients_have_per_request_limits_without_inference():
    config = defaults()
    config["tasks"]["answer"].update(context=8192, output=2048, timeout=75, thinking=False)
    client = get_llm("custom-example:4b", processing_config=validate(config))
    assert (client.num_ctx, client.num_predict, client.reasoning) == (8192, 2048, False)
    assert client.client_kwargs["timeout"] == 75


def test_preparation_temperature_defaults_to_zero_without_changing_other_tasks():
    config = defaults()

    assert config["tasks"]["preparation"]["temperature"] == 0
    assert config["tasks"]["answer"]["temperature"] == 0.7


def test_legacy_processing_settings_gain_review_document_limit_on_read(tmp_path):
    store = ProcessingSettings(DocumentLibrary(tmp_path / "catalogue.sqlite3"))
    with closing(store.library.connect()) as connection, connection:
        row = connection.execute(
            "SELECT payload FROM processing_configuration WHERE id=1",
        ).fetchone()
        payload = json.loads(row["payload"])
        del payload["preparation"]["max_documents"]
        connection.execute(
            "UPDATE processing_configuration SET payload=? WHERE id=1",
            (json.dumps(payload),),
        )

    state = store.read()

    assert state["config"]["preparation"]["max_documents"] == 4
    with closing(store.library.connect()) as connection:
        persisted = json.loads(connection.execute(
            "SELECT payload FROM processing_configuration WHERE id=1",
        ).fetchone()["payload"])
    assert "max_documents" not in persisted["preparation"]


@pytest.mark.parametrize("enabled,expected_requests", [(False, 1), (True, 2)])
def test_configured_recovery_toggle_bounds_failed_answer_requests(statement, enabled, expected_requests):
    app, identifier = statement
    config = app.settings.read()["config"]
    config["recovery"]["enabled"] = enabled
    search = DocumentSearch(app.library, SyntheticEmbeddings(), config["embedding"]["model"],
                            processing_config=config)
    answer = Mock(return_value=AIMessage(content="not JSON"))
    with pytest.raises(DocumentQueryError):
        search.answer("What is the closing balance?", RunnableLambda(answer), [identifier])
    assert answer.call_count == expected_requests


def test_readable_document_remains_available_when_page_preview_fails(tmp_path, monkeypatch):
    source = tmp_path / "receipt.png"
    source.write_bytes(b"synthetic image")
    monkeypatch.setattr(document_library, "safely_extract", Mock(
        return_value=Extraction([Segment("Total: 12.00", {"image": 1})], [], "extracted")))
    monkeypatch.setattr(document_web, "page_count", Mock(return_value=1))
    renderer = Mock(side_effect=DocumentQueryError("Synthetic rendering failure"))
    monkeypatch.setattr(document_web, "render_pages", renderer)
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    identifier = library.ingest(source)
    app = DocumentWebApp(library, lambda ids, model: SimpleNamespace(
        search=DocumentSearch(library, SyntheticEmbeddings(), defaults()["embedding"]["model"],
                              processing_config=app.settings.read()["config"]), model=object()))
    result = app.execute(payload("process_selected", [identifier], model="qwen3.5:4b", include_notes=False))
    status = app.options()["documents"][0]["processing"]
    assert result["coverage"]["failed_documents"] == 0
    assert status["state"] == "ready_with_limitations"
    assert any("Synthetic rendering failure" in message for message in status["limitations"])
    assert not status["visual_ready"] and status["text_ready"]
    renderer.assert_called_once()


def test_unicode_embedding_chunks_preserve_all_source_characters(tmp_path):
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    source = tmp_path / "unicode.txt"
    source.write_text("\u754c" * 1400)
    identifier = library.ingest(source)
    snapshot = library.snapshots([identifier])[0]
    config = defaults()
    config["embedding"]["context"] = 512
    config["search"]["overlap_chars"] = 0
    passages = make_passages(snapshot, config)
    assert "".join(passage.text for passage in passages) == snapshot.extraction["segments"][0]["text"]
    assert all(len(passage.embedding_text.encode()) <= 480 for passage in passages)


@pytest.mark.parametrize("filler", ["x", "\u754c"])
def test_default_answer_context_can_use_full_sized_index_passages(tmp_path, monkeypatch, filler):
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    app = DocumentWebApp(library)
    config = app.settings.read()["config"]
    source = tmp_path / "terms.txt"
    source.write_text("Rent is 100.00 monthly. " + filler * 2000)
    identifier = library.ingest(source)
    search = DocumentSearch(library, SyntheticEmbeddings(), config["embedding"]["model"],
                            processing_config=config)
    search.index([identifier])
    def answer(model, prompt, *args, **kwargs):
        limit = (config["tasks"]["answer"]["context"] - config["tasks"]["answer"]["output"]
                 - 256 - document_search.RETRY_RESERVE_BYTES)
        assert len(prompt.to_string().encode()) <= limit
        kwargs["stats"].update(requests=1, last_no_relevant=0)
        return "Rent is 100.00 monthly. [1]"
    monkeypatch.setattr(document_search, "generate", answer)
    model = get_llm(config["tasks"]["answer"]["model"], processing_config=config)
    result = search.answer("How much is rent?", model, [identifier])
    assert result.evidence
    text = library.snapshots([identifier])[0].extraction["segments"][0]["text"]
    for evidence in result.evidence:
        location = evidence["location"]
        assert text[location["char_start"]:location["char_end"]] == evidence["text"]
    if filler == "\u754c":
        assert result.coverage["evidence_shortened_by_budget"] == 1


def test_ocr_configuration_versions_only_extraction_settings(tmp_path, monkeypatch):
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    source = tmp_path / "receipt.png"
    source.write_bytes(b"synthetic image")
    extract = Mock(return_value=Extraction([Segment("Total: 12.00", {"image": 1})], [], "extracted"))
    monkeypatch.setattr(document_library, "safely_extract", extract)
    monkeypatch.setattr(document_library, "extractor_version", lambda _: "synthetic-v1")
    options = defaults()["ocr"]
    identifier = library.ingest(source, ocr_options=options)
    first = library.snapshots([identifier])[0].version_id
    library.ingest(source, ocr_options=dict(options, worker_timeout=600))
    assert library.snapshots([identifier])[0].version_id == first
    library.ingest(source, ocr_options=dict(options, dpi=400))
    assert library.snapshots([identifier])[0].version_id != first
    assert extract.call_count == 2


def test_financial_rows_reconcile_exact_decimals_and_keep_source_spans(statement):
    app, identifier = statement
    result = app.execute(payload("inspect_structured", [identifier]))["coverage"]["structured_result"]
    assert result["reconciliation"]["calculated_closing"] == "0.30"
    assert result["reconciliation"]["status"] == "candidate_reconciled"
    assert not result["human_verified"] and not result["exhaustive"]
    snapshot = app.library.snapshots([identifier])[0]
    for row in result["rows"]:
        span = row["support"]
        assert snapshot.extraction["segments"][span["segment"] - 1]["text"][span["char_start"]:span["char_end"]] == span["quote"]
    snapshot.extraction["segments"][0]["text"] = snapshot.extraction["segments"][0]["text"].replace("0.20", "O.20")
    failed = analyze(snapshot, defaults()["profiles"]["financial"], defaults()["validation"])
    assert len(failed["unparsed"]) == 1
    assert failed["reconciliation"]["status"] == "needs_review"


def test_profile_changes_block_inspection_until_prepared_again(statement):
    app, identifier = statement
    app.execute(payload("set_document_profile", [identifier], profile="legal"))
    with pytest.raises(DocumentQueryError, match="not ready"):
        app.execute(payload("inspect_structured", [identifier]))
    state = app.settings.read()
    del state["config"]["profiles"]["legal"]
    with pytest.raises(DocumentQueryError, match="Reassign"):
        app.settings.save(state["config"], state["revision"])


def test_fact_review_and_previewed_decimal_sum_are_available_without_model_calls(statement):
    app, identifier = statement
    prepared = app.execute(payload("inspect_structured", [identifier]))["coverage"]["structured_result"]
    ids = []
    for row in prepared["rows"]:
        fact = {"document_id": identifier, "version_id": prepared["version_id"], "name": row["description"],
                "kind": "money", "value": row["credit"], "unit": "", "currency": "USD", "period": "once",
                "conditions": "", "uncertainty": "", "support": [row["support"]], "candidate_id": ""}
        saved = app.execute(payload("save_fact", [identifier], fact=fact, confirm=True))
        ids.append(saved["coverage"]["facts_result"]["fact_id"])
    listed = app.execute(payload("list_facts", [identifier]))["coverage"]["facts_result"]["records"]
    assert all(record["usable_for_queries"] for record in listed)
    preview = app.execute(payload("preview_facts", [identifier], fact_ids=ids, facts_operation="sum"))
    token = preview["coverage"]["facts_result"]["preview_token"]
    total = app.execute(payload("calculate_facts", [identifier], fact_ids=ids, facts_operation="sum", preview_token=token))
    assert total["coverage"]["facts_result"]["value"] == "0.30"
    assert not total["coverage"]["facts_result"]["document_total"]
    app.execute(payload("review_fact", [identifier], fact_id=ids[0], fact_revision=1, decision="unreviewed"))
    with pytest.raises(DocumentQueryError, match="changed since preview"):
        app.execute(payload("calculate_facts", [identifier], fact_ids=ids, facts_operation="sum", preview_token=token))


def test_unconfirmed_or_foreign_facts_cannot_be_silently_included(statement):
    app, identifier = statement
    with pytest.raises(DocumentQueryError, match="cannot broaden"):
        app.execute(payload("preview_facts", [identifier], fact_ids=["foreign"], facts_operation="sum"))


def test_legal_cost_passages_and_receipt_reconciliation_preserve_uncertainty(tmp_path):
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    source = tmp_path / "lease.txt"
    source.write_text("Rent: 1000 monthly, unless a written amendment applies.\n"
                      "Water fees are payable only when billed.\nNo deposit amount is shown.")
    identifier = library.ingest(source)
    snapshot = library.snapshots([identifier])[0]
    config = defaults()
    result = analyze(snapshot, config["profiles"]["legal"], config["validation"])
    assert len(result["cost_passages"]) == 3
    assert "unless" in result["cost_passages"][0]["text"]
    assert not result["human_verified"] and not result["exhaustive"]
    snapshot.extraction["segments"][0]["text"] = "Subtotal: 10.00\nTax: 0.70\nTotal: 10.71"
    receipt = analyze(snapshot, config["profiles"]["receipt"], config["validation"])
    assert receipt["reconciliation"]["status"] == "candidate_reconciled"
    config["validation"]["tolerance"] = "0"
    receipt = analyze(snapshot, config["profiles"]["receipt"], config["validation"])
    assert receipt["reconciliation"]["status"] == "needs_review"


def test_mixed_document_qualification_is_bound_to_settings_and_digest(tmp_path, monkeypatch):
    config = defaults()
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    monkeypatch.setattr(document_vision_benchmark, "installed_models",
                        lambda endpoint: {"qwen3.5:4b": "synthetic-digest"})
    client = Mock()
    client.show.return_value.capabilities = ["completion", "vision"]
    monkeypatch.setattr(document_vision_benchmark, "Client", Mock(return_value=client))
    answers = {question: expected for _, question, expected in document_vision_benchmark.fixtures()}
    extra = {"What is the total?": "12.50", "What is the closing balance?": "100.00",
             "What are the wages?": "1200.00", "What is the deposit?": "250.00",
             "Who is the beneficiary?": "Example Beneficiary", "What is the input voltage?": "12 V"}
    async def review(question, images, model, **kwargs):
        value = answers.get(question)
        if value is None:
            value = extra.get(question.removesuffix(" Return only the requested value."))
        return [{"answer": value or "Not shown", "uncertainty": "" if value else "Blank page"}]
    monkeypatch.setattr(document_vision_benchmark, "review_images", review)
    result = document_vision_benchmark.qualify(library, processing_config=config)
    assert result["results"][0]["correct"] == 17 and result["selected_model"] == "qwen3.5:4b"
    assert document_vision_benchmark.qualified_model(library, processing_config=config)[1] == 17
    config["tasks"]["vision"]["context"] = 8192
    with pytest.raises(DocumentQueryError, match="unqualified"):
        document_vision_benchmark.qualified_model(library, processing_config=config)
