"""File-configured logging with explicit per-request model JSON capture."""

import json
import logging
import traceback
from functools import wraps
from logging.handlers import RotatingFileHandler
from pathlib import Path
from time import perf_counter
from typing import Callable, ParamSpec, TypeVar
from uuid import uuid4

import httpx
from langchain_core.prompt_values import ChatPromptValue

from document_cancellation import RequestCancelled

LOGGER = logging.getLogger("archive_it")
LOGGER.addHandler(logging.NullHandler())
LOGGER.propagate = False
P = ParamSpec("P")
T = TypeVar("T")


class JSONFormatter(logging.Formatter):
    """Emit one JSON object per event, excluding exception text and arbitrary extras."""

    def format(self, record: logging.LogRecord) -> str:
        event = {
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "pid": record.process,
            "thread": record.threadName,
            "message": record.getMessage(),
        }
        if hasattr(record, "model_payload"):
            event.update(record.model_payload)
            event["message"] = f"{record.model_payload['operation']} {record.model_payload['event']}"
        return json.dumps(event, ensure_ascii=False)


def log_json_event(operation: str, event: str, payload: object, **metadata: object) -> None:
    LOGGER.info(
        "%s %s%s json=\n%s", operation, event,
        "".join(f" {key}={value}" for key, value in metadata.items()),
        json.dumps(payload, ensure_ascii=False, indent=2),
        extra={"model_payload": {
            "operation": operation, "event": event, "payload": payload, **metadata,
        }},
    )


def configure_logging(config_path: str | Path) -> Path:
    """Configure one rotating handler; paths are relative to the config file."""
    path = Path(config_path).resolve()
    settings = json.loads(path.read_text(encoding="utf-8"))
    required = {"level", "file", "max_bytes", "retained_files"}
    if (not isinstance(settings, dict) or not required <= settings.keys()
            or settings.keys() - required - {"format"}):
        raise ValueError("Logging config must contain level, file, max_bytes, retained_files.")
    output_format = settings.get("format", "json")
    if output_format not in ("json", "text"):
        raise ValueError("Logging format must be json or text.")
    if settings["level"] not in ("INFO", "DEBUG"):
        raise ValueError("Logging level must be INFO or DEBUG.")
    if not isinstance(settings["file"], str) or not settings["file"].strip():
        raise ValueError("Logging file must be a non-empty path.")
    if type(settings["max_bytes"]) is not int or settings["max_bytes"] < 1024:
        raise ValueError("Logging max_bytes must be an integer of at least 1024.")
    if type(settings["retained_files"]) is not int or settings["retained_files"] < 2:
        raise ValueError("Logging retained_files must be an integer of at least 2.")
    log_path = path.parent / settings["file"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        log_path, maxBytes=settings["max_bytes"],
        backupCount=settings["retained_files"] - 1, encoding="utf-8",
    )
    handler.setFormatter(JSONFormatter() if output_format == "json" else logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s pid=%(process)d thread=%(threadName)s %(message)s"
    ))
    for previous in LOGGER.handlers[:]:
        LOGGER.removeHandler(previous)
        previous.close()
    if log_path.stat().st_size:
        with log_path.open(encoding="utf-8") as existing:
            previous_json = existing.readline().lstrip().startswith("{")
        if previous_json != (output_format == "json"):
            handler.doRollover()
    LOGGER.addHandler(handler)
    LOGGER.setLevel(settings["level"])
    LOGGER.info("Logging configured level=%s format=%s max_bytes=%d retained_files=%d",
                settings["level"], output_format, settings["max_bytes"], settings["retained_files"])
    return log_path


def log_failure(operation: str, error: Exception) -> None:
    """Log exception type and stack locations, never exception text or locals."""
    LOGGER.error("%s failed error_type=%s", operation, type(error).__name__)
    if LOGGER.isEnabledFor(logging.DEBUG):
        for frame in traceback.extract_tb(error.__traceback__):
            LOGGER.debug("Failure frame file=%s line=%d function=%s",
                         frame.filename, frame.lineno, frame.name)


def log_prompt_content(
    operation: str, prompt: ChatPromptValue, *, stage: str,
    batch: int | str = 1, attempt: int = 1,
) -> None:
    """Log complete model input only when the caller explicitly opts in."""
    log_json_event(operation, "application_prompt", {
        "messages": [{"role": message.type, "content": message.content}
                     for message in prompt.to_messages()],
    }, stage=stage, batch=batch, attempt=attempt)


class ModelJSONCapture:
    """Capture request JSON and assemble responses without changing model streams."""

    def __init__(self, operation: str) -> None:
        self.operation = operation
        self.request_id = uuid4().hex
        self.pending = b""
        self.chunk = 0
        self.payload: dict = {}
        self.message: dict = {}
        self.content: list[str] = []
        self.thinking: list[str] = []
        self.emitted = False

    def request(self, request: httpx.Request) -> None:
        def redact_images(value: object) -> object:
            if isinstance(value, dict):
                return {
                    key: "[image data redacted]" if key == "images" else redact_images(item)
                    for key, item in value.items()
                }
            if isinstance(value, list):
                return [redact_images(item) for item in value]
            if isinstance(value, str) and value.startswith("data:image/"):
                return "[image data redacted]"
            return value

        log_json_event(self.operation, "model_request", redact_images(json.loads(request.content)),
                       request_id=self.request_id)

    async def async_request(self, request: httpx.Request) -> None:
        self.request(request)

    def record(self, data: bytes, *, final: bool = False) -> None:
        self.pending += data
        while b"\n" in self.pending:
            line, self.pending = self.pending.split(b"\n", 1)
            self.log_line(line)
        if final and self.pending:
            self.log_line(self.pending)
            self.pending = b""
        if final:
            self.finish()

    def log_line(self, line: bytes) -> None:
        if line.strip():
            self.chunk += 1
            payload = json.loads(line)
            message = payload.get("message", {})
            self.payload.update({key: value for key, value in payload.items() if key != "message"})
            for key, value in message.items():
                if key == "content":
                    self.content.append(value)
                elif key == "thinking":
                    self.thinking.append(value)
                elif key == "tool_calls":
                    self.message.setdefault(key, []).extend(value)
                else:
                    self.message[key] = value
            if payload.get("done") is True:
                self.finish()

    def finish(self) -> None:
        if self.emitted or not self.chunk:
            return
        self.emitted = True
        if self.content:
            self.message["content"] = "".join(self.content)
        if self.thinking:
            self.message["thinking"] = "".join(self.thinking)
        if self.message:
            self.payload["message"] = self.message
        log_json_event(
            self.operation, "model_response", self.payload,
            capture_format="assembled", chunks=self.chunk,
            stream_complete=self.payload.get("done") is True,
            request_id=self.request_id,
        )

    def response(self, response: httpx.Response) -> None:
        if response.is_stream_consumed:
            self.record(response.content, final=True)
            return
        if not isinstance(response.stream, httpx.SyncByteStream):
            raise TypeError("Expected synchronous model response stream.")
        response.stream = CapturedSyncStream(response.stream, self)

    async def async_response(self, response: httpx.Response) -> None:
        if response.is_stream_consumed:
            self.record(response.content, final=True)
            return
        if not isinstance(response.stream, httpx.AsyncByteStream):
            raise TypeError("Expected asynchronous model response stream.")
        response.stream = CapturedAsyncStream(response.stream, self)


def model_capture_settings(settings: dict, operation: str) -> dict:
    capture = ModelJSONCapture(operation)
    settings = dict(settings)
    for key, hooks in (
        ("sync_client_kwargs", {"request": [capture.request], "response": [capture.response]}),
        ("async_client_kwargs", {
            "request": [capture.async_request], "response": [capture.async_response],
        }),
    ):
        client_settings = dict(settings.get(key) or {})
        existing = client_settings.get(
            "event_hooks", (settings.get("client_kwargs") or {}).get("event_hooks", {}),
        )
        client_settings["event_hooks"] = {
            name: [*existing.get(name, []), *callbacks] for name, callbacks in hooks.items()
        }
        settings[key] = client_settings
    return settings


class CapturedSyncStream(httpx.SyncByteStream):
    def __init__(self, stream: httpx.SyncByteStream, capture: ModelJSONCapture) -> None:
        self.stream, self.capture = stream, capture

    def __iter__(self):
        for data in self.stream:
            self.capture.record(data)
            yield data
        self.capture.record(b"", final=True)

    def close(self) -> None:
        try:
            self.stream.close()
        finally:
            self.capture.finish()


class CapturedAsyncStream(httpx.AsyncByteStream):
    def __init__(self, stream: httpx.AsyncByteStream, capture: ModelJSONCapture) -> None:
        self.stream, self.capture = stream, capture

    async def __aiter__(self):
        async for data in self.stream:
            self.capture.record(data)
            yield data
        self.capture.record(b"", final=True)

    async def aclose(self) -> None:
        try:
            await self.stream.aclose()
        finally:
            self.capture.finish()


def log_activity(operation: str) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Record timing and failures without inspecting arguments or return values."""
    def decorate(function: Callable[P, T]) -> Callable[P, T]:
        @wraps(function)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
            started = perf_counter()
            LOGGER.debug("%s started", operation)
            try:
                result = function(*args, **kwargs)
            except RequestCancelled:
                LOGGER.info("%s cancelled", operation)
                raise
            except Exception as error:
                log_failure(operation, error)
                raise
            finally:
                LOGGER.debug("%s finished elapsed_ms=%.2f",
                             operation, (perf_counter() - started) * 1000)
            return result
        return wrapped
    return decorate
