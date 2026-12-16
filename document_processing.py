"""Durable preparation state for the browser's explicit processing workflow."""

import hashlib
import json
from contextlib import closing
from pathlib import Path

from document_library import DocumentLibrary, DocumentQueryError, FORMATS


class DocumentsNotReady(DocumentQueryError):
    def __init__(self, documents: list[dict]) -> None:
        super().__init__("Selected documents are not ready for this operation. Open Processing to review readiness and retry.")
        self.documents = documents


class ProcessingStore:
    def __init__(self, library: DocumentLibrary) -> None:
        self.library = library
        with closing(library.connect()) as connection, connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS web_processing (
                    document_id TEXT PRIMARY KEY REFERENCES documents(id),
                    source_stamp TEXT, state TEXT NOT NULL, stage TEXT NOT NULL,
                    error TEXT, completed_at TEXT
                );
                CREATE TABLE IF NOT EXISTS web_publications (
                    version_id INTEGER PRIMARY KEY REFERENCES versions(id),
                    index_profile TEXT NOT NULL, note_model TEXT,
                    limitations TEXT NOT NULL, text_ready INTEGER NOT NULL,
                    visual_ready INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS web_page_previews (
                    version_id INTEGER NOT NULL REFERENCES versions(id),
                    page INTEGER NOT NULL, image BLOB NOT NULL,
                    PRIMARY KEY(version_id, page)
                );
                CREATE TABLE IF NOT EXISTS web_page_counts (
                    version_id INTEGER PRIMARY KEY REFERENCES versions(id),
                    page_count INTEGER NOT NULL
                );
            """)
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(web_processing)")}
            if "completed_at" not in columns:
                connection.execute("ALTER TABLE web_processing ADD COLUMN completed_at TEXT")
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(web_publications)")}
            if "settings_profile" not in columns:
                connection.execute("ALTER TABLE web_publications ADD COLUMN settings_profile TEXT NOT NULL DEFAULT ''")

    def recover(self) -> None:
        with closing(self.library.connect()) as connection, connection:
            connection.execute(
                "UPDATE web_processing SET state='awaiting_processing', "
                "error='Processing was interrupted. Run Processing again to resume.' "
                "WHERE state='processing'"
            )

    def invalidate_indexes(self) -> None:
        with closing(self.library.connect()) as connection, connection:
            connection.execute("DELETE FROM web_publications")

    def queue(self, path: Path) -> tuple[str, str]:
        path = path.resolve()
        if path.suffix.casefold() not in FORMATS:
            raise DocumentQueryError("Unsupported document format.")
        if not path.is_file():
            raise DocumentQueryError("Source file is missing or is not a regular file.")
        stat = path.stat()
        stamp = json.dumps([stat.st_size, stat.st_mtime_ns])
        identifier = hashlib.sha256(str(path).encode("utf-8")).hexdigest()
        with closing(self.library.connect()) as connection, connection:
            previous = connection.execute(
                "SELECT source_stamp FROM web_processing WHERE document_id=?", (identifier,),
            ).fetchone()
            exists = connection.execute("SELECT id FROM documents WHERE id=?", (identifier,)).fetchone()
            published = connection.execute(
                "SELECT 1 FROM documents d JOIN web_publications p ON p.version_id=d.current_version "
                "WHERE d.id=?", (identifier,),
            ).fetchone()
            connection.execute(
                "INSERT OR IGNORE INTO documents(id, source_path) VALUES (?, ?)", (identifier, str(path)),
            )
            if previous is not None and previous["source_stamp"] == stamp:
                return identifier, "unchanged"
            connection.execute(
                "INSERT INTO web_processing(document_id, source_stamp, state, stage, error) "
                "VALUES (?, ?, ?, 'queued', NULL) "
                "ON CONFLICT(document_id) DO UPDATE SET source_stamp=excluded.source_stamp, "
                "state=excluded.state, stage=excluded.stage, error=NULL",
                (identifier, stamp, "update_pending" if published else "awaiting_processing"),
            )
        return identifier, "updated" if exists else "new"

    def state(self, identifier: str, state: str, stage: str, error: str | None = None) -> None:
        with closing(self.library.connect()) as connection, connection:
            connection.execute(
                "INSERT INTO web_processing(document_id, source_stamp, state, stage, error) "
                "VALUES (?, NULL, ?, ?, ?) "
                "ON CONFLICT(document_id) DO UPDATE SET state=excluded.state, "
                "stage=excluded.stage, error=excluded.error", (identifier, state, stage, error),
            )

    def publish(self, identifier: str, version: int, profile: str, note_model: str | None,
                limitations: list[str], *, text_ready: bool = True, visual_ready: bool = False,
                settings_profile: str = "") -> None:
        with closing(self.library.connect()) as connection, connection:
            current = connection.execute(
                "SELECT current_version FROM documents WHERE id=?", (identifier,),
            ).fetchone()
            if current is None or current["current_version"] != version:
                raise DocumentQueryError("Document version changed during processing. Rerun Processing.")
            connection.execute(
                "INSERT OR REPLACE INTO web_publications "
                "(version_id,index_profile,note_model,limitations,text_ready,visual_ready,settings_profile) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (version, profile, note_model, json.dumps(limitations), int(text_ready), int(visual_ready),
                 settings_profile),
            )
            connection.execute(
                "INSERT INTO web_processing(document_id, source_stamp, state, stage, error, completed_at) "
                "VALUES (?, NULL, ?, 'published', NULL, strftime('%Y-%m-%dT%H:%M:%fZ','now')) "
                "ON CONFLICT(document_id) DO UPDATE SET state=excluded.state, "
                "stage=excluded.stage, error=NULL, completed_at=excluded.completed_at",
                (identifier, "ready_with_limitations" if limitations else "ready"),
            )

    def status(self, documents: list[dict], profile: str, *,
               settings_profiles: dict[str, str] | None = None, allow_legacy: bool = True) -> dict[str, dict]:
        with closing(self.library.connect()) as connection:
            jobs = {row["document_id"]: dict(row) for row in connection.execute("SELECT * FROM web_processing")}
            publications = {row["version_id"]: dict(row) for row in connection.execute(
                "SELECT * FROM web_publications WHERE index_profile=?", (profile,),
            )}
        result = {}
        for document in documents:
            job = jobs.get(document["id"])
            publication = publications.get(document["current_version"])
            stale_settings = bool(publication and settings_profiles is not None
                                  and publication["settings_profile"] != settings_profiles[document["id"]]
                                  and (publication["settings_profile"] or not allow_legacy))
            if stale_settings:
                publication = None
            state = job["state"] if job else "awaiting_processing"
            if state.startswith("ready") and publication is None:
                state = "awaiting_processing"
            result[document["id"]] = {
                "state": state,
                "stage": job["stage"] if job else "queued",
                "error": job["error"] if job else None,
                "published_version": document["current_version"] if publication else None,
                "limitations": json.loads(publication["limitations"]) if publication else [],
                "text_ready": bool(publication["text_ready"]) if publication else False,
                "visual_ready": bool(publication["visual_ready"]) if publication else False,
                "completed_at": job["completed_at"] if job else None,
                "settings_changed": stale_settings,
            }
        return result

    def require_ready(self, documents: list[dict], profile: str, *, visual: bool = False,
                      settings_profiles: dict[str, str] | None = None, allow_legacy: bool = True) -> dict[str, int]:
        statuses = self.status(documents, profile, settings_profiles=settings_profiles, allow_legacy=allow_legacy)
        capability = "visual_ready" if visual else "text_ready"
        blocked = [{"document_id": entry["id"], "filename": Path(entry["source_path"]).name,
                    **statuses[entry["id"]]}
                   for entry in documents if not statuses[entry["id"]]["state"].startswith("ready")
                   or not statuses[entry["id"]][capability]]
        if blocked:
            raise DocumentsNotReady(blocked)
        return {entry["id"]: entry["current_version"] for entry in documents}

    def page_count(self, version: int) -> int | None:
        with closing(self.library.connect()) as connection:
            row = connection.execute(
                "SELECT page_count FROM web_page_counts WHERE version_id=?", (version,),
            ).fetchone()
        return row["page_count"] if row is not None else None

    def set_page_count(self, version: int, count: int) -> None:
        with closing(self.library.connect()) as connection, connection:
            connection.execute("INSERT OR REPLACE INTO web_page_counts VALUES (?, ?)", (version, count))

    def page(self, version: int, page: int) -> bytes:
        with closing(self.library.connect()) as connection:
            row = connection.execute(
                "SELECT image FROM web_page_previews WHERE version_id=? AND page=?", (version, page),
            ).fetchone()
        if row is None:
            raise DocumentQueryError("Prepared page image is missing. Run Processing, then retry visual review.")
        return row["image"]

    def save_page(self, version: int, page: int, image: bytes) -> None:
        with closing(self.library.connect()) as connection, connection:
            connection.execute(
                "INSERT OR REPLACE INTO web_page_previews VALUES (?, ?, ?)", (version, page, image),
            )

    def pages(self, version: int) -> set[int]:
        with closing(self.library.connect()) as connection:
            return {row["page"] for row in connection.execute(
                "SELECT page FROM web_page_previews WHERE version_id=?", (version,),
            )}
