"""Qualify local visual models against labeled synthetic invoice fields."""

import asyncio
import io
import re
from contextlib import closing
from decimal import Decimal

import httpx
from ollama import Client, ResponseError
from PIL import Image, ImageDraw, ImageFont

from chatbot_tech_doc import OLLAMA_BASE_URL
from document_library import DocumentLibrary, DocumentQueryError
from document_vision import VisionResponseError, review_images

SUITE = "synthetic-invoice-fields-v2"
CANDIDATES = ("gemma3:4b", "qwen3.5:4b", "qwen3-vl:8b-instruct")
MIN_CORRECT = 7
TOTAL_FIELDS = 10


def fixtures() -> list[tuple[bytes, str, str]]:
    invoices = [
        [("Inspection", "0.00"), ("Oil change", "78.70"), ("Tire rotation", "39.95"),
         ("Battery service", "59.95"), ("Brake service", "119.95")],
        [("Engine diagnostic", "87.25"), ("Air filter", "24.40"), ("Coolant service", "132.60"),
         ("Wiper blades", "31.15"), ("Alignment", "94.80")],
    ]
    fixtures_list = []
    font = ImageFont.load_default(size=30)
    small = ImageFont.load_default(size=23)
    for number, rows in enumerate(invoices, 1):
        image = Image.new("RGB", (1100, 1300), "white")
        draw = ImageDraw.Draw(image)
        draw.text((50, 45), f"SYNTHETIC SERVICE INVOICE {number}", font=font, fill="black")
        for x, label in ((55, "Description"), (555, "Parts"), (715, "Labor"), (875, "Line total")):
            draw.text((x, 110), label, font=small, fill="black")
        for index, (name, amount) in enumerate(rows):
            y = 180 + index * 160
            draw.rectangle((40, y - 10, 1060, y + 120), outline="black", width=2)
            draw.text((55, y), name, font=font, fill="black")
            total = Decimal(amount)
            parts = (total / 3).quantize(Decimal("0.01"))
            labor = total - parts
            for x, value in ((555, parts), (715, labor), (875, total)):
                draw.text((x, y + 50), f"${value:.2f}", font=small, fill="black")
        subtotal = sum(Decimal(amount) for _, amount in rows)
        tax = (subtotal * Decimal("0.07")).quantize(Decimal("0.01"))
        draw.text((550, 1020), f"Subtotal: ${subtotal:.2f}", font=small, fill="black")
        draw.text((550, 1060), f"Tax: ${tax:.2f}", font=small, fill="black")
        draw.text((550, 1100), f"Total: ${subtotal + tax:.2f}", font=small, fill="black")
        output = io.BytesIO()
        image.save(output, format="PNG")
        image.close()
        for name, amount in rows:
            question = (f"What is the line total for {name}? In the answer field return "
                        "only the amount with two decimal places, with no other text.")
            fixtures_list.append((output.getvalue(), question, amount))
    return fixtures_list


def amount_matches(answer: str, expected: str) -> bool:
    match = re.fullmatch(r"\s*\$?\s*(\d{1,6}\.\d{2})\s*", answer)
    return bool(match and match.group(1) == expected)


def installed_models() -> dict[str, str]:
    client = Client(host=OLLAMA_BASE_URL, timeout=30, trust_env=False)
    try:
        return {entry.model: entry.digest for entry in client.list().models
                if entry.model and entry.digest}
    except (httpx.HTTPError, ResponseError, TimeoutError) as error:
        raise DocumentQueryError("Cannot list local visual models. Check the Ollama service.") from error
    finally:
        client.close()


def _create_table(connection) -> None:
    connection.execute(
        "CREATE TABLE IF NOT EXISTS vision_qualification ("
        "id INTEGER PRIMARY KEY CHECK(id=1), model TEXT NOT NULL, digest TEXT NOT NULL, "
        "suite TEXT NOT NULL, correct INTEGER NOT NULL, total INTEGER NOT NULL)"
    )


def qualified_model(library: DocumentLibrary) -> tuple[str, int]:
    with closing(library.connect()) as connection, connection:
        _create_table(connection)
        row = connection.execute(
            "SELECT model, digest, suite, correct, total FROM vision_qualification WHERE id=1"
        ).fetchone()
    if (row is None or row["suite"] != SUITE or row["total"] != TOTAL_FIELDS
            or not MIN_CORRECT <= row["correct"] <= TOTAL_FIELDS or row["model"] not in CANDIDATES):
        raise DocumentQueryError(
            "No qualified visual model. Run: .venv/bin/python document_library.py qualify-vision"
        )
    if installed_models().get(row["model"]) != row["digest"]:
        raise DocumentQueryError(
            "Qualified visual model is missing or changed. Run: "
            ".venv/bin/python document_library.py qualify-vision"
        )
    return row["model"], row["correct"]


def qualify(library: DocumentLibrary) -> dict:
    cases = fixtures()
    if len(cases) != TOTAL_FIELDS:
        raise RuntimeError("Visual benchmark fixture count is invalid.")
    with closing(library.connect()) as connection, connection:
        _create_table(connection)
        connection.execute("DELETE FROM vision_qualification WHERE id=1")
    available = installed_models()
    results = []
    for model in CANDIDATES:
        if model not in available:
            results.append({"model": model, "status": "not_installed"})
            continue
        correct = 0
        invalid = 0
        try:
            for image, question, expected in cases:
                try:
                    answers = asyncio.run(review_images(question, [image], model))
                except VisionResponseError:
                    invalid += 1
                    continue
                correct += int(amount_matches(answers[0]["answer"], expected))
        except DocumentQueryError as error:
            results.append({"model": model, "status": "error", "reason": str(error)})
            continue
        result = {"model": model, "correct": correct, "total": TOTAL_FIELDS, "invalid": invalid,
                  "status": "passed" if correct >= MIN_CORRECT else "failed"}
        results.append(result)
        if correct >= MIN_CORRECT:
            if installed_models().get(model) != available[model]:
                raise DocumentQueryError("Visual model changed during qualification; retry.")
            with closing(library.connect()) as connection, connection:
                connection.execute(
                    "INSERT INTO vision_qualification VALUES (1, ?, ?, ?, ?, ?)",
                    (model, available[model], SUITE, correct, TOTAL_FIELDS),
                )
            return {"suite": SUITE, "minimum_correct": MIN_CORRECT,
                    "selected_model": model, "results": results}
    return {"suite": SUITE, "minimum_correct": MIN_CORRECT, "selected_model": None,
            "results": results}
