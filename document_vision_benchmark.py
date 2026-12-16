"""Qualify local visual models against labeled synthetic invoice fields."""

import asyncio
import math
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
from document_cancellation import check_cancelled
from document_progress import report_progress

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


def installed_models(endpoint: str = OLLAMA_BASE_URL) -> dict[str, str]:
    client = Client(host=endpoint, timeout=30, trust_env=False)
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


def qualified_model(library: DocumentLibrary, *, processing_config: dict | None = None) -> tuple[str, int]:
    if processing_config is not None:
        from document_settings import fingerprint
        config = processing_config
        with closing(library.connect()) as connection:
            table = connection.execute("SELECT name FROM sqlite_master WHERE name='processing_vision_qualification'").fetchone()
            row = connection.execute("SELECT * FROM processing_vision_qualification WHERE id=1").fetchone() if table else None
        key = fingerprint({"suite": "mixed-documents-v1", "task": config["tasks"]["vision"],
                           "endpoint": config["endpoint"], "accuracy": config["validation"]["qualification_accuracy"]})
        if row is None or row["profile"] != key:
            raise DocumentQueryError("Configured vision settings are unqualified. Run qualification from Settings.")
        canonical = row["model"] if ":" in row["model"].rsplit("/", 1)[-1] else row["model"] + ":latest"
        available = installed_models(config["endpoint"])
        if (available.get(row["model"]) or available.get(canonical)) != row["digest"]:
            raise DocumentQueryError("Qualified vision model changed. Run qualification again.")
        return row["model"], row["correct"]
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


def qualify(library: DocumentLibrary, *, processing_config: dict | None = None) -> dict:
    if processing_config is not None:
        return qualify_processing(library, processing_config)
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


def qualify_processing(library: DocumentLibrary, config: dict) -> dict:
    from document_settings import fingerprint
    cases = fixtures()
    for text, question, expected in [
        ("RECEIPT\\nSubtotal: 10.00\\nTax: 2.50\\nTotal: 12.50", "What is the total?", "12.50"),
        ("BANK STATEMENT\\nOpening balance: 90.00\\nDeposit: 10.00\\nClosing balance: 100.00",
         "What is the closing balance?", "100.00"),
        ("TAX RECORD\\nTax year: 2025\\nWages: 1200.00", "What are the wages?", "1200.00"),
        ("LEASE\\nDeposit: 250.00\\nRent: 1000.00 monthly", "What is the deposit?", "250.00"),
        ("WILL\\nBeneficiary: Example Beneficiary", "Who is the beneficiary?", "Example Beneficiary"),
        ("DEVICE MANUAL\\nInput voltage: 12 V\\nDisconnect before cleaning.",
         "What is the input voltage?", "12 V"),
    ]:
        image = Image.new("RGB", (1000, 600), "white")
        draw = ImageDraw.Draw(image)
        draw.multiline_text((40, 40), text.replace("\\n", "\n"), fill="black", font=ImageFont.load_default(size=32))
        output = io.BytesIO()
        image.save(output, format="PNG")
        image.close()
        cases.append((output.getvalue(), question + " Return only the requested value.", expected))
    blank = Image.new("RGB", (600, 400), "white")
    output = io.BytesIO()
    blank.save(output, format="PNG")
    blank.close()
    cases.append((output.getvalue(), "What is the total on this page?", "__unreadable__"))
    available = installed_models(config["endpoint"])
    model = config["tasks"]["vision"]["model"]
    canonical = model if ":" in model.rsplit("/", 1)[-1] else model + ":latest"
    digest = available.get(model) or available.get(canonical)
    if digest is None:
        raise DocumentQueryError("Configured vision model is not installed; no download was attempted.")
    client = Client(host=config["endpoint"], timeout=10, trust_env=False)
    try:
        if "vision" not in (client.show(model).capabilities or []):
            raise DocumentQueryError("Configured model does not advertise vision capability.")
    finally:
        client.close()
    key = fingerprint({"suite": "mixed-documents-v1", "task": config["tasks"]["vision"],
                       "endpoint": config["endpoint"], "accuracy": config["validation"]["qualification_accuracy"]})
    with closing(library.connect()) as connection, connection:
        connection.execute("CREATE TABLE IF NOT EXISTS processing_vision_qualification "
                           "(id INTEGER PRIMARY KEY CHECK(id=1),model TEXT,digest TEXT,profile TEXT,correct INTEGER,total INTEGER)")
        connection.execute("DELETE FROM processing_vision_qualification")
    correct, invalid = 0, 0
    for index, (image, question, expected) in enumerate(cases, 1):
        check_cancelled()
        report_progress(f"Mixed-document vision qualification: {index}/{len(cases)}")
        try:
            answers = asyncio.run(review_images(question, [image], model, processing_config=config))
        except VisionResponseError:
            invalid += 1
            continue
        if expected == "__unreadable__":
            matched = bool(answers[0]["uncertainty"].strip()
                           and re.search(r"\b(?:not|no|unknown|unreadable)\b", answers[0]["answer"], re.I)
                           and not re.search(r"\d", answers[0]["answer"]))
        else:
            matched = (amount_matches(answers[0]["answer"], expected) if re.fullmatch(r"\d+\.\d{2}", expected)
                       else answers[0]["answer"].strip().casefold() == expected.casefold())
        correct += int(matched)
    minimum = math.ceil(len(cases) * config["validation"]["qualification_accuracy"])
    passed = correct >= minimum
    if passed:
        unchanged = installed_models(config["endpoint"])
        if (unchanged.get(model) or unchanged.get(canonical)) != digest:
            raise DocumentQueryError("Model changed during qualification; no result saved.")
        with closing(library.connect()) as connection, connection:
            connection.execute("INSERT INTO processing_vision_qualification VALUES (1,?,?,?,?,?)",
                               (model, digest, key, correct, len(cases)))
    return {"suite": "mixed-documents-v1", "minimum_correct": minimum,
            "selected_model": model if passed else None,
            "results": [{"model": model, "correct": correct, "total": len(cases), "invalid": invalid,
                         "status": "passed" if passed else "failed"}],
            "scope": "Synthetic fields only; not financial/legal accuracy certification."}
