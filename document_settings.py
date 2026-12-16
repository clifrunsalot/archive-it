"""Validated, locally persisted, application-scoped processing configuration."""

import hashlib
import json
import re
from contextlib import closing
from copy import deepcopy

from document_library import DocumentQueryError


def defaults() -> dict:
    task = {"model": "qwen3.5:4b", "thinking": False, "context": 4096,
            "output": 1024, "timeout": 180, "temperature": 0.7,
            "top_p": 0.8, "top_k": 20, "repeat_penalty": 1.0}
    profiles = {
        "general": ("General documents", "general", [],
                    "Extract important facts, terms, conditions and uncertainties."),
        "financial": ("Bank statements & financial tables", "financial",
                      ["statement", "debit", "credit", "balance"],
                      "Preserve transaction dates, descriptions, debit/credit columns, "
                      "opening and closing balances. Never calculate or invent missing amounts."),
        "tax": ("Tax records", "general", ["tax", "w-2", "1099"],
                "Preserve form identifiers, tax years, box labels, amounts and uncertainties. "
                "Do not infer tax treatment or provide tax advice."),
        "legal": ("Leases, wills & contracts", "legal", ["lease", "will", "contract"],
                  "Inventory obligations, costs, dates, conditions and exceptions, "
                  "including cross-references. Preserve exact supporting quotations."),
        "manual": ("Device manuals", "general", ["manual", "guide"],
                   "Preserve procedures, specifications, warnings and section references."),
        "receipt": ("Receipts & invoices", "receipt", ["receipt", "invoice"],
                    "Preserve merchant, date, line items, subtotal, tax and total. "
                    "Distinguish charges from totals; never infer illegible amounts."),
    }
    return {
        "endpoint": "http://127.0.0.1:11434",
        "tasks": {name: dict(
            task, output=512 if name == "planning" else 1024,
            temperature=0.0 if name == "preparation" else task["temperature"],
        )
                  for name in ("answer", "preparation", "planning", "vision")},
        "embedding": {"model": "nomic-embed-text", "context": 2048, "timeout": 120},
        "search": {"chunk_chars": 1200, "overlap_chars": 160, "limit": 6,
                   "prompt_bytes": 6000},
        "ocr": {"language": "eng", "psm": 3, "dpi": 300, "max_pixels": 16000000,
                "max_source_pixels": 40000000, "max_pages": 1000,
                "page_timeout": 60, "worker_timeout": 300, "threads": 1,
                "min_native_chars": 0},
        "preparation": {"max_seconds": 600, "max_calls": 80, "max_batches": 128,
                        "max_documents": 4, "embed_batch": 16},
        "recovery": {"enabled": True, "model": "qwen3.5:4b", "max_attempts": 2},
        "validation": {"currency": "USD", "decimal_separator": ".",
                       "tolerance": "0.01", "qualification_accuracy": 1.0,
                       "columns": {"date": ["date", "transaction date"],
                                   "description": ["description", "details"],
                                   "debit": ["debit", "withdrawals"],
                                   "credit": ["credit", "deposits"],
                                   "balance": ["balance"]},
                       "opening_labels": ["opening balance", "beginning balance"],
                       "closing_labels": ["closing balance", "ending balance"],
                       "receipt_labels": ["subtotal", "tax", "total"],
                       "cost_terms": ["rent", "fee", "deposit", "charge", "penalty",
                                      "utility", "utilities", "water", "sewer",
                                      "maintenance", "repair", "damage", "insurance"]},
        "profiles": {key: {"name": name, "kind": kind, "keywords": keywords,
                          "instructions": instructions, "ocr_psm": None}
                     for key, (name, kind, keywords, instructions) in profiles.items()},
        "default_profile": "general",
    }


def _fields(value: object, expected: dict, label: str) -> dict:
    if not isinstance(value, dict) or value.keys() != expected.keys():
        raise DocumentQueryError(f"{label}: missing or unexpected settings.")
    return value


def _integer(value: object, low: int, high: int, label: str) -> None:
    if type(value) is not int or not low <= value <= high:
        raise DocumentQueryError(f"{label} must be an integer from {low} to {high}.")


def _number(value: object, low: float, high: float, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise DocumentQueryError(f"{label} must be from {low} to {high}.")


def _model(value: object) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[\w./:-]{1,200}", value):
        raise DocumentQueryError("Enter a valid model tag.")


def validate(value: object) -> dict:
    template = defaults()
    body = _fields(value, template, "Processing configuration")
    endpoint = body["endpoint"]
    if (not isinstance(endpoint, str) or len(endpoint) > 2048
            or not re.fullmatch(r"https?://[^/?#@\s]+(?::\d+)?", endpoint)):
        raise DocumentQueryError("Ollama endpoint must be an HTTP(S) origin without credentials or a path.")
    for name, task in _fields(body["tasks"], template["tasks"], "Tasks").items():
        _fields(task, template["tasks"][name], name)
        _model(task["model"])
        if task["thinking"] is not None and type(task["thinking"]) is not bool:
            raise DocumentQueryError("Thinking must be on, off, or model default.")
        _integer(task["context"], 2048, 32768, "Context")
        _integer(task["output"], 128, 16384, "Output")
        if task["output"] + 1024 > task["context"]:
            raise DocumentQueryError("Reserve at least 1024 context tokens for input.")
        _integer(task["timeout"], 10, 7200, "Request deadline")
        _number(task["temperature"], 0, 2, "Temperature")
        _number(task["top_p"], 0.01, 1, "Top-p")
        _integer(task["top_k"], 1, 100, "Top-k")
        _number(task["repeat_penalty"], 0.1, 2, "Repetition penalty")
    embedding = _fields(body["embedding"], template["embedding"], "Embeddings")
    _model(embedding["model"])
    _integer(embedding["context"], 256, 32768, "Embedding context")
    _integer(embedding["timeout"], 10, 7200, "Embedding timeout")
    search = _fields(body["search"], template["search"], "Search")
    _integer(search["chunk_chars"], 128, 8000, "Chunk characters")
    _integer(search["overlap_chars"], 0, search["chunk_chars"] // 2, "Overlap")
    _integer(search["limit"], 1, 10, "Retrieved passages")
    _integer(search["prompt_bytes"], 2000, 64000, "Prompt bytes")
    ocr = _fields(body["ocr"], template["ocr"], "OCR")
    if not isinstance(ocr["language"], str) or not re.fullmatch(r"[a-zA-Z0-9_]+(?:\+[a-zA-Z0-9_]+)*", ocr["language"]):
        raise DocumentQueryError("OCR language must use installed Tesseract language codes.")
    for key, low, high in (
        ("psm", 3, 13), ("dpi", 100, 600), ("max_pixels", 1000000, 40000000),
        ("max_source_pixels", 1000000, 100000000), ("max_pages", 1, 1000),
        ("page_timeout", 5, 600), ("worker_timeout", 10, 7200), ("threads", 1, 4),
        ("min_native_chars", 0, 1000),
    ):
        _integer(ocr[key], low, high, key)
    if ocr["max_pixels"] > ocr["max_source_pixels"] or ocr["page_timeout"] > ocr["worker_timeout"]:
        raise DocumentQueryError("OCR render/page limits must not exceed source/worker limits.")
    prep = _fields(body["preparation"], template["preparation"], "Preparation")
    for key, low, high in (("max_seconds", 30, 7200), ("max_calls", 1, 1000),
                          ("max_batches", 1, 2000), ("max_documents", 1, 100),
                          ("embed_batch", 1, 64)):
        _integer(prep[key], low, high, key)
    recovery = _fields(body["recovery"], template["recovery"], "Recovery")
    if type(recovery["enabled"]) is not bool:
        raise DocumentQueryError("Recovery enabled must be true or false.")
    _model(recovery["model"])
    _integer(recovery["max_attempts"], 1, 2, "Generation attempts")
    check = _fields(body["validation"], template["validation"], "Validation")
    if not isinstance(check["currency"], str) or not re.fullmatch(r"[A-Z]{3}", check["currency"]):
        raise DocumentQueryError("Currency must be a three-letter code.")
    if check["decimal_separator"] not in (".", ","):
        raise DocumentQueryError("Choose a decimal point or comma.")
    if not isinstance(check["tolerance"], str) or not re.fullmatch(r"0(?:\.\d{1,6})?", check["tolerance"]):
        raise DocumentQueryError("Reconciliation tolerance must be a decimal string below one.")
    _number(check["qualification_accuracy"], 0.5, 1, "Qualification accuracy")
    _fields(check["columns"], template["validation"]["columns"], "Financial columns")
    for words in [*check["columns"].values(), *[check[key] for key in
                  ("opening_labels", "closing_labels", "receipt_labels", "cost_terms")]]:
        if (not isinstance(words, list) or not 1 <= len(words) <= 30
                or any(not isinstance(word, str) or not 1 <= len(word.strip()) <= 100 for word in words)):
            raise DocumentQueryError("Extraction labels must be lists of bounded nonempty strings.")
    labels = [label.casefold() for words in check["columns"].values() for label in words]
    if len(set(labels)) != len(labels):
        raise DocumentQueryError("Financial column aliases must be distinct.")
    profiles = body["profiles"]
    if not isinstance(profiles, dict) or not 1 <= len(profiles) <= 30:
        raise DocumentQueryError("Configure one to thirty document profiles.")
    for key, profile in profiles.items():
        if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,49}", key):
            raise DocumentQueryError("Profile IDs must be lowercase identifiers.")
        _fields(profile, template["profiles"]["general"], "Document profile")
        for field, limit in (("name", 100), ("instructions", 2000)):
            if not isinstance(profile[field], str) or not 1 <= len(profile[field].strip()) <= limit:
                raise DocumentQueryError(f"Profile {field} must contain 1 to {limit} characters.")
        if profile["kind"] not in ("general", "financial", "legal", "receipt"):
            raise DocumentQueryError("Unknown extraction/validation profile kind.")
        if (not isinstance(profile["keywords"], list) or len(profile["keywords"]) > 30
                or any(not isinstance(word, str) or not 1 <= len(word.strip()) <= 100
                       for word in profile["keywords"])):
            raise DocumentQueryError("Profile keywords must be bounded nonempty strings.")
        if profile["ocr_psm"] is not None:
            _integer(profile["ocr_psm"], 3, 13, "Profile OCR layout")
    if not isinstance(body["default_profile"], str) or body["default_profile"] not in profiles:
        raise DocumentQueryError("Default profile must exist.")
    canonical = deepcopy(body)
    for task in canonical["tasks"].values():
        for key in ("temperature", "top_p", "repeat_penalty"):
            task[key] = float(task[key])
    canonical["validation"]["qualification_accuracy"] = float(check["qualification_accuracy"])
    if len(json.dumps(canonical).encode()) > 24000:
        raise DocumentQueryError("Configuration exceeds 24 KB. Shorten profile instructions or reduce profiles.")
    return canonical


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def chat_options(config: dict, task: str) -> dict:
    settings = config["tasks"][task]
    return {"base_url": config["endpoint"], "reasoning": settings["thinking"],
            "temperature": settings["temperature"], "top_p": settings["top_p"],
            "top_k": settings["top_k"], "repeat_penalty": settings["repeat_penalty"],
            "num_ctx": settings["context"], "num_predict": settings["output"],
            "client_kwargs": {"timeout": settings["timeout"], "trust_env": False}}


def retry_attempts(config: dict) -> int:
    return config["recovery"]["max_attempts"] if config["recovery"]["enabled"] else 1


class ProcessingSettings:
    def __init__(self, library) -> None:
        self.library = library
        with closing(library.connect()) as connection, connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS processing_configuration (
                    id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS document_processing_profiles (
                    document_id TEXT PRIMARY KEY REFERENCES documents(id),
                    profile TEXT
                );
            """)
            initial = defaults()
            if connection.execute("SELECT 1 FROM documents LIMIT 1").fetchone():
                from document_search import CHUNK_CHARS, CHUNK_OVERLAP
                initial["search"]["chunk_chars"] = CHUNK_CHARS
                initial["search"]["overlap_chars"] = CHUNK_OVERLAP
            legacy = connection.execute(
                "SELECT name FROM sqlite_master WHERE name='web_model_settings'").fetchone()
            if legacy:
                old = connection.execute("SELECT answer,preparation FROM web_model_settings WHERE id=1").fetchone()
                if old:
                    initial["tasks"]["answer"]["model"] = old["answer"]
                    initial["tasks"]["preparation"]["model"] = old["preparation"]
            search_table = connection.execute(
                "SELECT name FROM sqlite_master WHERE name='search_settings'").fetchone()
            if search_table:
                old_index = connection.execute("SELECT profile FROM search_settings WHERE id=1").fetchone()
                if old_index:
                    try:
                        saved = json.loads(old_index["profile"])
                        initial["search"]["chunk_chars"] = saved["chunk_chars"]
                        initial["search"]["overlap_chars"] = saved["overlap"]
                        initial["embedding"]["model"] = saved["model"]
                    except (ValueError, KeyError, TypeError) as error:
                        raise DocumentQueryError("Existing index configuration is invalid; rebuild it before migration.") from error
            validate(initial)
            connection.execute("INSERT OR IGNORE INTO processing_configuration VALUES (1,1,?)",
                               (json.dumps(initial),))

    def read(self) -> dict:
        with closing(self.library.connect()) as connection:
            row = connection.execute("SELECT revision,payload FROM processing_configuration WHERE id=1").fetchone()
        if row is None:
            raise DocumentQueryError("Processing configuration is missing.")
        try:
            value = json.loads(row["payload"])
            if isinstance(value, dict) and isinstance(value.get("preparation"), dict):
                value["preparation"].setdefault(
                    "max_documents", defaults()["preparation"]["max_documents"],
                )
            config = validate(value)
        except (ValueError, TypeError) as error:
            raise DocumentQueryError("Stored processing configuration is invalid; restore valid settings.") from error
        return {"revision": row["revision"], "config": config}

    def save(self, value: object, revision: object) -> dict:
        config = validate(value)
        if type(revision) is not int:
            raise DocumentQueryError("Settings require the revision currently displayed.")
        with closing(self.library.connect()) as connection, connection:
            previous = connection.execute("SELECT payload FROM processing_configuration WHERE id=1").fetchone()
            assigned = connection.execute(
                "SELECT DISTINCT profile FROM document_processing_profiles WHERE profile IS NOT NULL").fetchall()
            if any(row["profile"] not in config["profiles"] for row in assigned):
                raise DocumentQueryError("Reassign documents before deleting an assigned profile.")
            cursor = connection.execute(
                "UPDATE processing_configuration SET revision=revision+1,payload=? WHERE id=1 AND revision=?",
                (json.dumps(config), revision))
            if cursor.rowcount != 1:
                raise DocumentQueryError("Settings changed elsewhere. Reload before saving.")
            def preparation_part(body):
                return {key: body[key] for key in ("endpoint", "ocr", "embedding", "profiles",
                                                  "preparation", "validation", "default_profile")} | {
                    "task": body["tasks"]["preparation"],
                    "search": {key: body["search"][key] for key in ("chunk_chars", "overlap_chars")}}
            publications = connection.execute("SELECT name FROM sqlite_master WHERE name='web_publications'").fetchone()
            if publications and previous and preparation_part(json.loads(previous["payload"])) != preparation_part(config):
                connection.execute("DELETE FROM web_publications WHERE settings_profile=''")
        return self.read()

    def assign(self, identifiers: list[str], profile: object) -> None:
        config = self.read()["config"]
        if profile is not None and (not isinstance(profile, str) or profile not in config["profiles"]):
            raise DocumentQueryError("Choose an existing document profile or Automatic.")
        with closing(self.library.connect()) as connection, connection:
            if not identifiers or any(connection.execute("SELECT 1 FROM documents WHERE id=?", (item,)).fetchone()
                                      is None for item in identifiers):
                raise DocumentQueryError("Select existing documents for the profile.")
            for item in identifiers:
                connection.execute("INSERT OR REPLACE INTO document_processing_profiles VALUES (?,?)", (item, profile))
                publications = connection.execute("SELECT name FROM sqlite_master WHERE name='web_publications'").fetchone()
                if publications:
                    connection.execute("DELETE FROM web_publications WHERE settings_profile='' AND version_id="
                                       "(SELECT current_version FROM documents WHERE id=?)", (item,))

    def profile(self, identifier: str, filename: str, config: dict) -> tuple[str, bool]:
        with closing(self.library.connect()) as connection:
            row = connection.execute("SELECT profile FROM document_processing_profiles WHERE document_id=?",
                                     (identifier,)).fetchone()
        if row and row["profile"] is not None:
            if row["profile"] not in config["profiles"]:
                raise DocumentQueryError("Assigned document profile was removed. Choose a new profile.")
            return row["profile"], True
        scores = {key: sum(word.casefold() in filename.casefold() for word in item["keywords"])
                  for key, item in config["profiles"].items()}
        best = max(scores, key=lambda key: scores[key])
        return (best if scores[best] else config["default_profile"]), False

    def preparation_profile(self, identifier: str, filename: str, config: dict) -> str:
        key, _ = self.profile(identifier, filename, config)
        return fingerprint({"ocr": config["ocr"], "embedding": config["embedding"],
                            "search": {k: config["search"][k] for k in ("chunk_chars", "overlap_chars")},
                            "preparation": config["tasks"]["preparation"],
                            "limits": config["preparation"], "validation": config["validation"],
                            "profile": config["profiles"][key], "endpoint": config["endpoint"]})
