"""Bounded, local PDF page extraction and image OCR in an isolated process."""

import json
import hashlib
import math
import os
import shutil
import signal
import subprocess
import sys
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from app_logging import LOGGER
from document_cancellation import RequestCancelled, check_cancelled

MAX_PIXELS = 16_000_000
MAX_SOURCE_PIXELS = 40_000_000
MAX_OCR_PAGES = 50
MAX_TEXT_CHARS = 2_000_000
MAX_RESULT_BYTES = 16_000_000
WORKER_TIMEOUT = 300
PAGE_TIMEOUT = 60
ERROR_CODES = {
    "ocr_engine_missing", "ocr_engine_failed", "ocr_timeout", "ocr_page_limit",
    "image_pixel_limit", "image_frames_not_supported", "render_failed",
    "extracted_text_limit", "worker_failed", "worker_output_invalid",
}


def extraction_options(options: dict) -> dict:
    return {key: options[key] for key in ("language", "psm", "dpi", "max_pixels",
                                         "max_source_pixels", "min_native_chars")}


class LocalExtractionError(ValueError):
    """Fixed reason code; parser/engine output never escapes into logs."""


def engine_version() -> str:
    engine = shutil.which("tesseract")
    if engine is None:
        return "missing"
    try:
        result = subprocess.run([engine, "--version"], capture_output=True, text=True,
                                timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise LocalExtractionError("ocr_engine_failed") from error
    first_line = result.stdout.splitlines()[0] if result.stdout else ""
    parts = first_line.split()
    if result.returncode or len(parts) != 2 or parts[0] != "tesseract":
        raise LocalExtractionError("ocr_engine_failed")
    return parts[1]


def extract_local(data: bytes, suffix: str, *, native_pdf: bool = False,
                  options: dict | None = None, cache_database: Path | None = None) -> dict:
    started = perf_counter()
    LOGGER.debug("Local extraction worker started format=%s bytes=%d native_pdf=%s "
                 "timeout_seconds=%d", suffix, len(data), native_pdf, WORKER_TIMEOUT)
    with TemporaryDirectory(prefix="archive-it-") as directory:
        folder = Path(directory)
        source, result = folder / ("input" + suffix), folder / "result.json"
        source.write_bytes(data)
        command = [sys.executable, str(Path(__file__).resolve()), str(source), str(result),
                   "native" if native_pdf else "ocr"]
        if options is not None:
            settings = dict(options)
            if cache_database is not None:
                settings["cache_database"] = str(cache_database)
                settings["cache_key"] = hashlib.sha256(
                    data + json.dumps(["ocr-v2", suffix, native_pdf, extraction_options(options)],
                                      sort_keys=True).encode()).hexdigest()
            config = folder / "settings.json"
            config.write_text(json.dumps(settings), encoding="utf-8")
            command.append(str(config))
        with (folder / "stderr").open("wb") as diagnostics:
            process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=diagnostics,
                                       start_new_session=True)
            try:
                if options is None:
                    process.wait(timeout=WORKER_TIMEOUT)
                else:
                    deadline = perf_counter() + options["worker_timeout"]
                    while True:
                        check_cancelled()
                        remaining = deadline - perf_counter()
                        if remaining <= 0:
                            raise subprocess.TimeoutExpired(command, 0)
                        try:
                            process.wait(timeout=min(1, remaining))
                            break
                        except subprocess.TimeoutExpired:
                            if perf_counter() >= deadline:
                                raise
            except RequestCancelled:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait()
                raise
            except subprocess.TimeoutExpired as error:
                # The worker owns its Tesseract children; stop only this process group.
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait()
                raise LocalExtractionError("ocr_timeout") from error
        if not result.exists() or result.stat().st_size > MAX_RESULT_BYTES:
            raise LocalExtractionError("worker_failed")
        try:
            payload = json.loads(result.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError) as error:
            raise LocalExtractionError("worker_output_invalid") from error
        if not isinstance(payload, dict):
            raise LocalExtractionError("worker_output_invalid")
        if process.returncode:
            reason = payload.get("error")
            raise LocalExtractionError(
                reason if isinstance(reason, str) and reason in ERROR_CODES else "worker_failed")
        pages = payload.get("pages")
        if not isinstance(pages, list) or not pages or any(
            not isinstance(page, dict) or set(page) != {"text", "ocr"}
            or not isinstance(page["text"], str) or type(page["ocr"]) is not bool
            for page in pages
        ):
            raise LocalExtractionError("worker_output_invalid")
        if sum(len(page["text"]) for page in pages) > MAX_TEXT_CHARS:
            raise LocalExtractionError("extracted_text_limit")
        for number, page in enumerate(pages, 1):
            LOGGER.debug("Local extraction page=%d text_chars=%d ocr=%s",
                         number, len(page["text"]), page["ocr"])
        LOGGER.debug("Local extraction worker finished pages=%d elapsed_ms=%.2f",
                     len(pages), (perf_counter() - started) * 1000)
        return payload


def ocr_image(image, folder: Path, number: int, options: dict | None = None) -> str:
    # Uniform backgrounds contain no visible text, regardless of paper color.
    with image.convert("L") as gray:
        low, high = gray.getextrema()
        if low == high:
            return ""
    engine = shutil.which("tesseract")
    if engine is None:
        raise LocalExtractionError("ocr_engine_missing")
    source, output = folder / f"page-{number}.png", folder / f"text-{number}"
    image.save(source)
    try:
        with (folder / "engine-stderr").open("wb") as diagnostics:
            try:
                completed = subprocess.run(
                    [engine, str(source), str(output), "-l",
                     options["language"] if options else "eng", "--psm",
                     str(options["psm"]) if options else "3",
                     *(["-c", "preserve_interword_spaces=1"] if options else [])],
                    stdout=subprocess.DEVNULL, stderr=diagnostics,
                    timeout=options["page_timeout"] if options else PAGE_TIMEOUT,
                    env=dict(os.environ, OMP_THREAD_LIMIT=str(options["threads"]) if options else "1"),
                    check=False,
                )
            except subprocess.TimeoutExpired as error:
                raise LocalExtractionError("ocr_timeout") from error
        text_file = output.with_suffix(".txt")
        if completed.returncode or not text_file.exists():
            raise LocalExtractionError("ocr_engine_failed")
        if text_file.stat().st_size > MAX_TEXT_CHARS * 4:
            raise LocalExtractionError("extracted_text_limit")
        return text_file.read_text(encoding="utf-8")
    finally:
        source.unlink(missing_ok=True)
        output.with_suffix(".txt").unlink(missing_ok=True)


def worker(source: Path, native_pdf: bool, options: dict | None = None) -> dict:
    from PIL import Image, ImageOps
    import pypdfium2 as pdfium

    pages = []
    total = 0
    max_pixels = options["max_pixels"] if options else MAX_PIXELS
    max_source_pixels = options["max_source_pixels"] if options else MAX_SOURCE_PIXELS
    dpi = options["dpi"] if options else 200
    cache = None
    if options and "cache_database" in options:
        cache = sqlite3.connect(options["cache_database"])
        cache.execute("CREATE TABLE IF NOT EXISTS extraction_page_cache "
                      "(profile TEXT,page INTEGER,text TEXT,ocr INTEGER,PRIMARY KEY(profile,page))")
        cache.commit()

    def saved(number: int) -> bool:
        if cache is None:
            return False
        assert options is not None
        row = cache.execute("SELECT text,ocr FROM extraction_page_cache WHERE profile=? AND page=?",
                            (options["cache_key"], number)).fetchone()
        if row is None:
            return False
        append(row[0], bool(row[1]), persist=False)
        return True

    def append(text: str, ocr: bool, *, persist: bool = True) -> None:
        nonlocal total
        total += len(text)
        if total > MAX_TEXT_CHARS:
            raise LocalExtractionError("extracted_text_limit")
        pages.append({"text": text, "ocr": ocr})
        if cache is not None and persist:
            assert options is not None
            cache.execute("INSERT OR REPLACE INTO extraction_page_cache VALUES (?,?,?,?)",
                          (options["cache_key"], len(pages), text, int(ocr)))
            cache.commit()

    if source.suffix == ".pdf":
        with pdfium.PdfDocument(source) as document:
            ocr_pages = 0
            for number in range(len(document)):
                if saved(number + 1):
                    ocr_pages += int(pages[-1]["ocr"])
                    if ocr_pages > (options["max_pages"] if options else MAX_OCR_PAGES):
                        raise LocalExtractionError("ocr_page_limit")
                    continue
                with closing(document[number]) as page:
                    text = ""
                    if native_pdf:
                        with closing(page.get_textpage()) as textpage:
                            text = textpage.get_text_bounded(errors="strict")
                    used_ocr = (not text.strip() or "\ufffd" in text
                                or options is not None and len(text.strip()) < options["min_native_chars"])
                    if used_ocr:
                        ocr_pages += 1
                        if ocr_pages > (options["max_pages"] if options else MAX_OCR_PAGES):
                            raise LocalExtractionError("ocr_page_limit")
                        width, height = page.get_size()
                        if not all(math.isfinite(x) and x > 0 for x in (width, height)):
                            raise LocalExtractionError("render_failed")
                        scale = min(dpi / 72, math.sqrt(max_pixels / (width * height)),
                                    6000 / max(width, height))
                        if math.ceil(width * scale) * math.ceil(height * scale) > max_pixels:
                            scale *= 0.99
                        # PDFium documents float scale; its untyped default is inferred as int.
                        with closing(page.render(scale=scale)) as bitmap:  # pyright: ignore[reportArgumentType]
                            with bitmap.to_pil() as image:
                                text = (ocr_image(image, source.parent, number + 1, options)
                                        if options is not None else ocr_image(image, source.parent, number + 1))
                    append(text, used_ocr and bool(text.strip()))
    else:
        try:
            original = Image.open(source)
        except Image.DecompressionBombError as error:
            raise LocalExtractionError("image_pixel_limit") from error
        with original:
            if original.width * original.height > max_source_pixels:
                raise LocalExtractionError("image_pixel_limit")
            count = getattr(original, "n_frames", 1)
            if options is None and count != 1:
                raise LocalExtractionError("image_frames_not_supported")
            if count > (options["max_pages"] if options else MAX_OCR_PAGES):
                raise LocalExtractionError("ocr_page_limit")
            for frame in range(count):
                if saved(frame + 1):
                    continue
                original.seek(frame)
                if original.width * original.height > max_source_pixels:
                    raise LocalExtractionError("image_pixel_limit")
                with ImageOps.exif_transpose(original) as upright, upright.convert("RGB") as image:
                    scale = min(1.0, math.sqrt(max_pixels / (image.width * image.height)),
                                6000 / max(image.size))
                    image.thumbnail((max(1, int(image.width * scale)),
                                     max(1, int(image.height * scale))))
                    append(ocr_image(image, source.parent, frame + 1, options) if options is not None
                           else ocr_image(image, source.parent, frame + 1), True)
    if cache is not None:
        cache.close()
    return {"pages": pages}


def main() -> int:
    source, destination = Path(sys.argv[1]), Path(sys.argv[2])
    try:
        options = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8")) if len(sys.argv) > 4 else None
        result = worker(source, sys.argv[3] == "native", options)
    except LocalExtractionError as error:
        destination.write_text(json.dumps({"error": str(error)}), encoding="utf-8")
        return 1
    except (OSError, ValueError, RuntimeError, OverflowError):
        # Process boundary: report a fixed reason, never native parser messages.
        destination.write_text(json.dumps({"error": "render_failed"}), encoding="utf-8")
        return 1
    destination.write_text(json.dumps(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
