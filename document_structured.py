"""Source-linked extraction candidates and decimal reconciliation, never human verdicts."""

import json
import re
from contextlib import closing
from decimal import Decimal, localcontext

from document_library import DocumentQueryError
from document_settings import fingerprint


def amount(text: str, separator: str) -> Decimal:
    value = text.strip()
    if len(value) > 40:
        raise ValueError("Amount is too long")
    negative = value.startswith("(") and value.endswith(")")
    if negative:
        value = value[1:-1]
    value = value.removeprefix("$").strip()
    group = "," if separator == "." else "."
    pattern = rf"-?(?:\d+|\d{{1,3}}(?:{re.escape(group)}\d{{3}})+)(?:{re.escape(separator)}\d{{1,6}})?"
    if not re.fullmatch(pattern, value):
        raise ValueError("Unrecognized amount")
    result = Decimal(value.replace(group, "").replace(separator, "."))
    return -result if negative else result


def _cells(text: str) -> list[str]:
    if text.startswith("["):
        try:
            value = json.loads(text)
        except ValueError:
            value = None
        if isinstance(value, list) and all(isinstance(cell, str) for cell in value):
            return [cell.strip() for cell in value]
    if "|" in text:
        return [cell.strip() for cell in text.strip().strip("|").split("|")]
    return re.split(r"\s{2,}|\t+", text.strip())


def analyze(snapshot, profile: dict, validation: dict) -> dict:
    rows, fields, costs, unparsed = [], [], [], []
    header = None
    starts = None
    separator = validation["decimal_separator"]
    aliases = {label.casefold(): field for field, labels in validation["columns"].items() for label in labels}
    label_groups = {"opening": validation["opening_labels"], "closing": validation["closing_labels"]}
    label_groups.update({name: [name] for name in validation["receipt_labels"]})
    cost_pattern = re.compile(r"\b(?:" + "|".join(re.escape(term) for term in validation["cost_terms"]) + r")\w*\b", re.I)
    for segment_number, segment in enumerate(snapshot.extraction["segments"], 1):
        offset = 0
        for raw in segment["text"].splitlines(keepends=True):
            line = raw.rstrip("\r\n")
            support = {"segment": segment_number, "char_start": offset,
                       "char_end": offset + len(line), "quote": line}
            offset += len(raw)
            if not line.strip():
                continue
            cells = _cells(line)
            names = [aliases.get(cell.casefold()) for cell in cells]
            if ("date" in names and "description" in names and ("debit" in names or "credit" in names)
                    and all(names) and len(set(names)) == len(names)):
                header = names
                starts = [match.start() for match in re.finditer(r"\S(?:.*?\S)?(?=\s{2,}|$)", line)]
                continue
            if profile["kind"] == "legal" and cost_pattern.search(line):
                costs.append({"text": line, "support": support, "location": segment["location"]})
            matched_field = False
            for name, labels in label_groups.items():
                for label in sorted(labels, key=len, reverse=True):
                    match = re.match(r"^\s*" + re.escape(label) + r"(?:\s*[:|]\s*|\s{2,})(.+?)\s*$", line, re.I)
                    if match:
                        matched_field = True
                        try:
                            value = format(amount(match[1], separator), "f")
                        except ValueError:
                            unparsed.append({"reason": "unreadable_amount", "support": support})
                        else:
                            fields.append({"name": name, "value": value, "support": support})
                        break
                if matched_field:
                    break
            if matched_field or profile["kind"] != "financial" or header is None:
                continue
            if not re.match(r"^\s*\d{1,4}[-/]\d{1,2}(?:[-/]\d{1,4})?\b", line):
                unparsed.append({"reason": "unrecognized_table_line", "support": support})
                continue
            if len(cells) != len(header) and starts and len(starts) == len(header):
                cells = [line[start:starts[index + 1] if index + 1 < len(starts) else len(line)].strip()
                         for index, start in enumerate(starts)]
            if len(cells) != len(header):
                unparsed.append({"reason": "column_count", "support": support})
                continue
            data = dict(zip(header, cells, strict=True))
            try:
                numbers = {name: format(amount(data[name], separator), "f") if data.get(name) else None
                           for name in ("debit", "credit", "balance")}
            except ValueError:
                unparsed.append({"reason": "unreadable_amount", "support": support})
                continue
            if not data["description"] or not (numbers["debit"] or numbers["credit"]):
                unparsed.append({"reason": "missing_transaction", "support": support})
                continue
            rows.append({"date": data["date"], "description": data["description"], **numbers,
                         "support": support, "location": segment["location"]})
    issues = ["Extraction candidates are unreviewed. Check originals before confirming facts.",
              f"Currency is configured as {validation['currency']}; confirm it against the source."]
    reconciliation = {"status": "unavailable"}
    unique = {}
    for item in fields:
        unique.setdefault(item["name"], []).append(item["value"])
    def single(name):
        values = unique.get(name, [])
        return Decimal(values[0]) if len(values) == 1 else None
    with localcontext() as context:
        context.prec = 50
        opening, closing = single("opening"), single("closing")
        if profile["kind"] == "financial" and rows and opening is not None and closing is not None:
            debits = sum((Decimal(row["debit"]) for row in rows if row["debit"] is not None), Decimal(0))
            credits = sum((Decimal(row["credit"]) for row in rows if row["credit"] is not None), Decimal(0))
            expected = opening + credits - debits
            difference = expected - closing
            running = opening
            running_errors = []
            for index, row in enumerate(rows, 1):
                running += (Decimal(row["credit"]) if row["credit"] is not None else Decimal(0))
                running -= (Decimal(row["debit"]) if row["debit"] is not None else Decimal(0))
                if row["balance"] is not None and abs(running - Decimal(row["balance"])) > Decimal(validation["tolerance"]):
                    running_errors.append(index)
            reconciliation = {"status": "candidate_reconciled" if not unparsed
                              and not running_errors and abs(difference) <= Decimal(validation["tolerance"]) else "needs_review",
                              "opening": str(opening), "debits": str(debits), "credits": str(credits),
                              "calculated_closing": str(expected), "reported_closing": str(closing),
                              "difference": str(difference), "running_balance_errors": running_errors}
        elif profile["kind"] == "receipt":
            subtotal, tax, total = single("subtotal"), single("tax"), single("total")
            if subtotal is not None and tax is not None and total is not None:
                difference = subtotal + tax - total
                reconciliation = {"status": "candidate_reconciled" if not unparsed
                                  and abs(difference) <= Decimal(validation["tolerance"]) else "needs_review",
                                  "difference": str(difference)}
    if unparsed:
        issues.append("Some rows or amounts could not be parsed; no completeness claim is available.")
    if reconciliation["status"] == "needs_review":
        issues.append("Reconciliation failed. Calculations are not verified.")
    return {"document_id": snapshot.document_id, "version_id": snapshot.version_id,
            "kind": profile["kind"], "rows": rows, "fields": fields, "cost_passages": costs,
            "unparsed": unparsed, "reconciliation": reconciliation, "warnings": issues,
            "human_verified": False, "exhaustive": False}


def prepare_structured(library, snapshot, profile: dict, validation: dict) -> dict:
    key = fingerprint({"protocol": "structured-v1", "profile": profile, "validation": validation})
    with closing(library.connect()) as connection, connection:
        connection.execute("CREATE TABLE IF NOT EXISTS prepared_structured "
                           "(version_id INTEGER,profile TEXT,payload TEXT,PRIMARY KEY(version_id,profile))")
        row = connection.execute("SELECT payload FROM prepared_structured WHERE version_id=? AND profile=?",
                                 (snapshot.version_id, key)).fetchone()
    if row:
        return json.loads(row["payload"])
    result = analyze(snapshot, profile, validation)
    with closing(library.connect()) as connection, connection:
        current = connection.execute("SELECT current_version FROM documents WHERE id=?",
                                     (snapshot.document_id,)).fetchone()
        if current is None or current["current_version"] != snapshot.version_id:
            raise DocumentQueryError("Document changed during structured preparation.")
        connection.execute("INSERT OR REPLACE INTO prepared_structured VALUES (?,?,?)",
                           (snapshot.version_id, key, json.dumps(result)))
    return result


def load_structured(library, version: int, profile: dict, validation: dict) -> dict:
    key = fingerprint({"protocol": "structured-v1", "profile": profile, "validation": validation})
    with closing(library.connect()) as connection:
        table = connection.execute("SELECT name FROM sqlite_master WHERE name='prepared_structured'").fetchone()
        row = connection.execute("SELECT payload FROM prepared_structured WHERE version_id=? AND profile=?",
                                 (version, key)).fetchone() if table else None
    if row is None:
        raise DocumentQueryError("Structured data is not prepared for these settings. Run Preparation.")
    return json.loads(row["payload"])
