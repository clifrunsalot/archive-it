import asyncio
import io
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from PIL import Image
from ollama import ResponseError

import document_library
import document_vision as vision
import document_vision_benchmark as benchmark
from app_logging import ModelJSONCapture
from document_cancellation import RequestCancelled, request_cancellation
from document_library import DocumentLibrary, DocumentQueryError, Extraction
from document_progress import progress_callback


@pytest.fixture
def image_library(tmp_path, monkeypatch):
    source = tmp_path / "receipt.png"
    Image.new("RGB", (200, 100), "white").save(source)
    monkeypatch.setattr(document_library, "safely_extract", lambda *_: Extraction([], [], "complete", False))
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    identifier = library.ingest(source)
    return library, identifier, source


def test_review_uses_stored_original_and_page_provenance(image_library, monkeypatch):
    library, identifier, source = image_library
    version_id, _, original = vision.stored_original(library, identifier)
    source.write_bytes(b"changed after ingestion")
    seen = []

    async def review(question, images, model):
        seen.extend(images)
        return [{"answer": "Labor: $12.", "uncertainty": "Verify the amount."}]

    monkeypatch.setattr(vision, "review_images", review)
    monkeypatch.setattr(benchmark, "qualified_model", lambda _: ("gemma3:4b", 7))
    result = vision.visual_review(library, identifier, "What is the labor charge?", [1])
    assert seen == vision.render_pages(original, ".png", [1])
    assert result["evidence"] == [f"Document version {version_id}, page 1"]
    assert result["coverage"]["semantic_support_verified"] is False
    assert result["coverage"]["all_extracted_text_processed"] is False
    assert "Verify the amount." in result["formatted"]
    assert result["page_results"] == [{"page": 1, "answer": "Labor: $12.", "uncertainty": "Verify the amount."}]
    assert "previews" not in result


def test_version_change_during_review_fails(image_library, monkeypatch):
    library, identifier, _ = image_library

    async def review(question, images, model):
        snapshot = library.snapshots([identifier])[0]
        snapshot.version_id += 1
        monkeypatch.setattr(library, "snapshots", lambda _: [snapshot])
        return [{"answer": "Answer", "uncertainty": ""}]

    monkeypatch.setattr(vision, "review_images", review)
    monkeypatch.setattr(benchmark, "qualified_model", lambda _: ("gemma3:4b", 7))
    with pytest.raises(DocumentQueryError, match="version changed"):
        vision.visual_review(library, identifier, "Question", [1])


def test_review_processes_full_53_page_document_one_at_a_time(tmp_path, monkeypatch):
    source = tmp_path / "pages.pdf"
    pages = [Image.new("RGB", (20, 20), (number * 4, 50, 100)) for number in range(53)]
    try:
        pages[0].save(source, format="PDF", save_all=True, append_images=pages[1:])
    finally:
        for image in pages:
            image.close()
    monkeypatch.setattr(document_library, "safely_extract", lambda *_: Extraction([], [], "complete", False))
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    identifier = library.ingest(source)
    seen = []

    async def review(question, images, model):
        assert len(images) == 1
        seen.append(images[0])
        return [{"answer": f"Answer {len(seen)}", "uncertainty": ""}]

    monkeypatch.setattr(vision, "review_images", review)
    monkeypatch.setattr(benchmark, "qualified_model", lambda _: ("gemma3:4b", 7))
    progress = []
    token = progress_callback.set(progress.append)
    try:
        result = vision.visual_review(library, identifier, "Question", list(range(1, 54)))
    finally:
        progress_callback.reset(token)
    assert progress[0:2] == ["Rendering page 1 (1/53)", "Reviewing page 1 (1/53)"]
    assert progress[-1] == "Reviewing page 53 (53/53)"
    assert len(seen) == 53 and len(set(seen)) == 53
    assert result["coverage"]["pages_reviewed"] == list(range(1, 54))
    assert "Page 53: Answer 53" in result["formatted"]
    assert [item["page"] for item in result["page_results"]] == list(range(1, 54))

    seen.clear()
    with pytest.raises(DocumentQueryError, match="outside"):
        vision.visual_review(library, identifier, "Question", [1, 54])
    assert not seen


def test_review_reports_failed_page_without_publishing_partial_answer(tmp_path, monkeypatch):
    source = tmp_path / "pages.pdf"
    with Image.new("RGB", (20, 20), "white") as first, Image.new("RGB", (20, 20), "black") as second:
        first.save(source, format="PDF", save_all=True, append_images=[second])
    monkeypatch.setattr(document_library, "safely_extract", lambda *_: Extraction([], [], "complete", False))
    library = DocumentLibrary(tmp_path / "catalogue.sqlite3")
    identifier = library.ingest(source)
    calls = 0

    async def review(question, images, model):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise DocumentQueryError("model timed out")
        return [{"answer": "First page", "uncertainty": ""}]

    monkeypatch.setattr(vision, "review_images", review)
    monkeypatch.setattr(benchmark, "qualified_model", lambda _: ("gemma3:4b", 7))
    with pytest.raises(DocumentQueryError, match="Page 2: model timed out"):
        vision.visual_review(library, identifier, "Question", [1, 2])


@pytest.mark.parametrize("pages", [[], [0], [True], [1, 1], [1, 2, 3, 4], [2]])
def test_invalid_image_page_selection(image_library, pages):
    library, identifier, _ = image_library
    _, suffix, data = vision.stored_original(library, identifier)
    with pytest.raises(DocumentQueryError):
        vision.render_pages(data, suffix, pages)


def test_pdf_page_selection_and_unsupported_format():
    output = io.BytesIO()
    with Image.new("RGB", (50, 50), "white") as first, Image.new("RGB", (50, 50), "black") as second:
        first.save(output, format="PDF", save_all=True, append_images=[second])
    images = vision.render_pages(output.getvalue(), ".pdf", [2, 1])
    assert len(images) == 2 and images[0] != images[1]
    with pytest.raises(DocumentQueryError, match="outside"):
        vision.render_pages(output.getvalue(), ".pdf", [3])
    with pytest.raises(DocumentQueryError, match="PDF and image"):
        vision.render_pages(b"text", ".txt", [1])


def test_visual_page_count_checks_pdf_images_and_invalid_sources():
    output = io.BytesIO()
    with Image.new("RGB", (20, 20), "white") as first, Image.new("RGB", (20, 20), "black") as second:
        first.save(output, format="PDF", save_all=True, append_images=[second])
    assert vision.page_count(output.getvalue(), ".pdf") == 2
    with Image.new("RGB", (20, 20), "white") as image:
        output = io.BytesIO()
        image.save(output, format="PNG")
    assert vision.page_count(output.getvalue(), ".png") == 1
    with pytest.raises(DocumentQueryError, match="Cannot read"):
        vision.page_count(b"broken", ".pdf")
    with pytest.raises(DocumentQueryError, match="Cannot read"):
        vision.page_count(b"broken", ".png")
    with pytest.raises(DocumentQueryError, match="PDF and image"):
        vision.page_count(b"text", ".txt")


def test_visual_page_count_rejects_multiframe_images():
    output = io.BytesIO()
    with Image.new("RGB", (20, 20), "white") as first, Image.new("RGB", (20, 20), "black") as second:
        first.save(output, format="TIFF", save_all=True, append_images=[second])
    with pytest.raises(DocumentQueryError, match="Multi-frame"):
        vision.page_count(output.getvalue(), ".tiff")


def test_preview_render_and_page_count_do_not_run_concurrently(monkeypatch):
    rendering = threading.Event()
    release = threading.Event()
    counting = threading.Event()

    def render(data, suffix, pages):
        rendering.set()
        assert release.wait(5)
        return [b"image"]

    def count(data, suffix):
        counting.set()
        return 1

    monkeypatch.setattr(vision, "_render_pages", render)
    monkeypatch.setattr(vision, "_page_count", count)
    first = threading.Thread(target=vision.render_pages, args=(b"data", ".pdf", [1]))
    second = threading.Thread(target=vision.page_count, args=(b"data", ".pdf"))
    first.start()
    assert rendering.wait(5)
    second.start()
    try:
        assert not counting.wait(0.1)
    finally:
        release.set()
        first.join(5)
        second.join(5)
    assert counting.is_set()


def test_vision_model_request_is_structured_and_closes_client(monkeypatch):
    client = Mock()
    client.chat = AsyncMock(return_value=SimpleNamespace(
        done_reason="stop",
        message=SimpleNamespace(content='{"answer":"$12","uncertainty":"Verify"}'),
    ))
    client.close = AsyncMock()
    monkeypatch.setattr(vision, "AsyncClient", lambda **kwargs: client)
    result = asyncio.run(vision.review_images("Charge?", [b"image"]))
    assert result == [{"answer": "$12", "uncertainty": "Verify"}]
    kwargs = client.chat.await_args.kwargs
    assert kwargs["model"] == "gemma3:4b"
    assert kwargs["messages"][1]["images"] == [b"image"]
    assert kwargs["format"] == vision.VISION_SCHEMA
    client.close.assert_awaited_once()


@pytest.mark.parametrize(("response", "message"), [
    (SimpleNamespace(done_reason="length", message=SimpleNamespace(content="")), "incomplete"),
    (SimpleNamespace(done_reason="stop", message=SimpleNamespace(content="not JSON")), "invalid JSON"),
    (SimpleNamespace(done_reason="stop", message=SimpleNamespace(content='{"answer":"x"}')), "invalid answer"),
])
def test_bad_vision_responses_fail_closed(monkeypatch, response, message):
    client = Mock(chat=AsyncMock(return_value=response), close=AsyncMock())
    monkeypatch.setattr(vision, "AsyncClient", lambda **kwargs: client)
    with pytest.raises(DocumentQueryError, match=message):
        asyncio.run(vision.review_images("Question", [b"image"]))
    client.close.assert_awaited_once()


def test_missing_vision_model_shows_install_command(monkeypatch):
    client = Mock(chat=AsyncMock(side_effect=ResponseError("not found", status_code=404)),
                  close=AsyncMock())
    monkeypatch.setattr(vision, "AsyncClient", lambda **kwargs: client)
    with pytest.raises(DocumentQueryError, match="ollama pull gemma3:4b"):
        asyncio.run(vision.review_images("Question", [b"image"]))
    client.close.assert_awaited_once()


def test_vision_deadline_cancels_inflight_request(monkeypatch):
    cancelled = []

    async def stalled(**kwargs):
        try:
            await asyncio.sleep(10)
        finally:
            cancelled.append(True)

    client = Mock(chat=AsyncMock(side_effect=stalled), close=AsyncMock())
    monkeypatch.setattr(vision, "AsyncClient", lambda **kwargs: client)
    monkeypatch.setattr(vision, "VISION_TIMEOUT", 0.02)
    with pytest.raises(DocumentQueryError, match="time limit"):
        asyncio.run(vision.review_images("Question", [b"image"]))
    assert cancelled == [True]
    client.close.assert_awaited_once()


def test_cancel_stops_inflight_visual_model_call(monkeypatch):
    event = threading.Event()
    cancelled = []

    async def stalled(**kwargs):
        try:
            await asyncio.sleep(10)
        finally:
            cancelled.append(True)

    client = Mock(chat=AsyncMock(side_effect=stalled), close=AsyncMock())
    monkeypatch.setattr(vision, "AsyncClient", lambda **kwargs: client)

    async def run():
        asyncio.get_running_loop().call_later(0.05, event.set)
        with pytest.raises(RequestCancelled):
            await asyncio.wait_for(vision.review_images("Question", [b"image"]), timeout=1)

    token = request_cancellation.set(event)
    try:
        asyncio.run(run())
    finally:
        request_cancellation.reset(token)
    assert cancelled == [True]
    client.close.assert_awaited_once()


def test_corrupt_stored_original_fails_integrity_check(image_library):
    library, identifier, _ = image_library
    with library.connect() as connection:
        connection.execute("UPDATE versions SET original=? WHERE document_id=?", (b"tampered", identifier))
    with pytest.raises(DocumentQueryError, match="integrity"):
        vision.stored_original(library, identifier)


def test_image_payload_redacted_from_request_capture(monkeypatch):
    captured = []
    monkeypatch.setattr("app_logging.log_json_event", lambda *args, **kwargs: captured.append(args[2]))
    request = httpx.Request("POST", "http://localhost/api/chat", json={
        "messages": [{"role": "user", "images": ["SECRET_BASE64"], "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,SECRET_BASE64"}},
        ]}],
    })
    ModelJSONCapture("test").request(request)
    assert "SECRET_BASE64" not in json.dumps(captured)
    assert "[image data redacted]" in json.dumps(captured)


@pytest.mark.parametrize(("answer", "expected"), [
    ("$78.70", True), ("78.70", True), ("$78.70 and $39.95", False),
    ("78.7", False), ("The charge is $78.70", False), ("$39.95", False),
])
def test_benchmark_requires_exact_single_amount(answer, expected):
    assert benchmark.amount_matches(answer, "78.70") is expected


def test_qualification_retries_failed_candidate_and_persists_passing_digest(image_library, monkeypatch):
    library, _, _ = image_library
    available = {"gemma3:4b": "a", "qwen3.5:4b": "b"}
    monkeypatch.setattr(benchmark, "installed_models", lambda: available)
    monkeypatch.setattr(benchmark, "fixtures", lambda: [(b"image", str(i), "12.00") for i in range(10)])
    calls = []

    async def review(question, images, model):
        calls.append(model)
        correct = 6 if model == "gemma3:4b" else 7
        return [{"answer": "$12.00" if int(question) < correct else "$99.00", "uncertainty": ""}]

    monkeypatch.setattr(benchmark, "review_images", review)
    result = benchmark.qualify(library)
    assert [r["correct"] for r in result["results"]] == [6, 7]
    assert result["selected_model"] == "qwen3.5:4b"
    assert calls == ["gemma3:4b"] * 10 + ["qwen3.5:4b"] * 10
    assert benchmark.qualified_model(library) == ("qwen3.5:4b", 7)
    available["qwen3.5:4b"] = "changed"
    with pytest.raises(DocumentQueryError, match="missing or changed"):
        benchmark.qualified_model(library)


def test_qualification_does_not_select_when_all_fail(image_library, monkeypatch):
    library, _, _ = image_library
    monkeypatch.setattr(benchmark, "installed_models", lambda: {"gemma3:4b": "a"})
    monkeypatch.setattr(benchmark, "fixtures", lambda: [(b"image", str(i), "12.00") for i in range(10)])

    async def review(question, images, model):
        return [{"answer": "$99.00", "uncertainty": ""}]

    monkeypatch.setattr(benchmark, "review_images", review)
    result = benchmark.qualify(library)
    assert result["selected_model"] is None
    assert result["results"][0]["correct"] == 0
    assert result["results"][1]["status"] == "not_installed"
    with pytest.raises(DocumentQueryError, match="No qualified"):
        benchmark.qualified_model(library)


def test_invalid_answers_count_against_score_and_stale_selection_is_cleared(image_library, monkeypatch):
    library, _, _ = image_library
    monkeypatch.setattr(benchmark, "installed_models", lambda: {"gemma3:4b": "a"})
    monkeypatch.setattr(benchmark, "fixtures", lambda: [(b"image", str(i), "12.00") for i in range(10)])

    async def review(question, images, model):
        if int(question) >= 6:
            raise vision.VisionResponseError("invalid answer")
        return [{"answer": "$12.00", "uncertainty": ""}]

    with library.connect() as connection:
        benchmark._create_table(connection)
        connection.execute("INSERT INTO vision_qualification VALUES (1, ?, ?, ?, ?, ?)",
                           ("gemma3:4b", "a", benchmark.SUITE, 10, 10))
    monkeypatch.setattr(benchmark, "review_images", review)
    result = benchmark.qualify(library)
    assert result["results"][0]["correct"] == 6
    assert result["results"][0]["invalid"] == 4
    assert result["selected_model"] is None
    with pytest.raises(DocumentQueryError, match="No qualified"):
        benchmark.qualified_model(library)


def test_qualification_clears_previous_selection_when_service_unavailable(image_library, monkeypatch):
    library, _, _ = image_library
    with library.connect() as connection:
        benchmark._create_table(connection)
        connection.execute("INSERT INTO vision_qualification VALUES (1, ?, ?, ?, ?, ?)",
                           ("gemma3:4b", "a", benchmark.SUITE, 10, 10))

    def unavailable():
        raise DocumentQueryError("Ollama unavailable")

    monkeypatch.setattr(benchmark, "installed_models", unavailable)
    with pytest.raises(DocumentQueryError, match="Ollama unavailable"):
        benchmark.qualify(library)
    with pytest.raises(DocumentQueryError, match="No qualified"):
        benchmark.qualified_model(library)


def test_qualification_retries_after_model_timeout(image_library, monkeypatch):
    library, _, _ = image_library
    monkeypatch.setattr(benchmark, "installed_models", lambda: {
        "gemma3:4b": "a", "qwen3.5:4b": "b",
    })
    monkeypatch.setattr(benchmark, "fixtures", lambda: [(b"image", str(i), "12.00") for i in range(10)])

    async def review(question, images, model):
        if model == "gemma3:4b":
            raise DocumentQueryError("Visual review exceeded its time limit; no answer published.")
        return [{"answer": "$12.00", "uncertainty": ""}]

    monkeypatch.setattr(benchmark, "review_images", review)
    result = benchmark.qualify(library)
    assert result["results"][0]["status"] == "error"
    assert "time limit" in result["results"][0]["reason"]
    assert result["selected_model"] == "qwen3.5:4b"
