"""Owner-controlled password verification for the local archive browser."""

import base64
import getpass
import hashlib
import hmac
import json
import os
import re
import secrets
import stat
import subprocess
import sys
import warnings
from pathlib import Path
from dataclasses import dataclass
from threading import Lock, RLock
from time import monotonic

from document_library import DocumentQueryError

_ITERATIONS = 600_000
_USERNAME = b"archive"


class PasswordVerifier:
    def __init__(self, salt: bytes, digest: bytes) -> None:
        self.salt = salt
        self.digest = digest
        self._verified: bytes | None = None
        self._next_attempt = 0.0
        self._lock = Lock()

    @classmethod
    def from_password(cls, password: str) -> "PasswordVerifier":
        if not 12 <= len(password) <= 1024:
            raise DocumentQueryError("Use a local archive password between 12 and 1024 characters.")
        salt = secrets.token_bytes(32)
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _ITERATIONS)
        return cls(salt, digest)

    def authorized(self, header: str | None) -> bool:
        if not header or len(header) > 8192:
            return False
        scheme, separator, encoded = header.partition(" ")
        if not separator or scheme.casefold() != "basic":
            return False
        try:
            credentials = base64.b64decode(encoded, validate=True)
        except ValueError:
            return False
        username, separator, password = credentials.partition(b":")
        if username != _USERNAME or not separator or not 12 <= len(password) <= 4096:
            return False
        fingerprint = hashlib.sha256(credentials).digest()
        with self._lock:
            if self._verified is not None and hmac.compare_digest(fingerprint, self._verified):
                return True
            now = monotonic()
            if now < self._next_attempt:
                return False
            self._next_attempt = now + 1
            digest = hashlib.pbkdf2_hmac("sha256", password, self.salt, _ITERATIONS)
            if not hmac.compare_digest(digest, self.digest):
                return False
            self._verified = fingerprint
            return True


PERMISSIONS = {
    "read": "Browse documents and original pages",
    "query": "Ask, search, summarize, compare, and visually review",
    "import": "Add documents and manage saved folders",
    "prepare": "Prepare documents and indexes",
    "settings": "Manage local model settings and qualification",
    "access": "Manage users and roles",
}
DEFAULT_ROLES = {
    "administrator": {"name": "Administrator", "permissions": list(PERMISSIONS)},
    "library-manager": {"name": "Library manager", "permissions": ["read", "import", "prepare", "settings"]},
    "researcher": {"name": "Researcher", "permissions": ["read", "query"]},
    "reader": {"name": "Reader", "permissions": ["read"]},
}
ACTION_PERMISSIONS = {
    **dict.fromkeys(("ask", "search", "summarize", "compare", "visual_review"), "query"),
    **dict.fromkeys(("index", "prepare", "process_all", "process_selected"), "prepare"),
    **dict.fromkeys(("import_file", "choose_files", "choose_folder", "add_folder",
                     "remove_folder", "refresh_folders"), "import"),
    **dict.fromkeys(("save_model_settings", "save_processing_settings", "qualify_vision"), "settings"),
    "set_document_profile": "prepare",
    "inspect_structured": "read",
    **dict.fromkeys(("save_fact", "review_fact"), "prepare"),
    "list_facts": "read",
    **dict.fromkeys(("preview_facts", "calculate_facts"), "query"),
}


@dataclass(frozen=True)
class Identity:
    username: str
    role: str
    permissions: frozenset[str]

    def public(self, roles: dict) -> dict:
        return {"username": self.username, "role": self.role,
                "role_name": roles[self.role]["name"], "permissions": sorted(self.permissions)}


@dataclass
class Session:
    username: str
    created: float
    used: float


class LoginError(DocumentQueryError):
    pass


class LocalWebAuth:
    """Local accounts with live role checks and origin-scoped browser sessions."""

    def __init__(self, salt: bytes, digest: bytes) -> None:
        self._users = {"archive": {"verifier": PasswordVerifier(salt, digest),
                                  "role": "administrator", "enabled": True}}
        self._roles = {key: {"name": role["name"], "permissions": list(role["permissions"])}
                       for key, role in DEFAULT_ROLES.items()}
        self._sessions: dict[str, Session] = {}
        self._lock = RLock()
        self._path: Path | None = None
        self._dummy = PasswordVerifier(secrets.token_bytes(32), secrets.token_bytes(32))

    @property
    def salt(self) -> bytes:
        return self._users["archive"]["verifier"].salt

    @property
    def digest(self) -> bytes:
        return self._users["archive"]["verifier"].digest

    @classmethod
    def from_password(cls, password: str) -> "LocalWebAuth":
        verifier = PasswordVerifier.from_password(password)
        return cls(verifier.salt, verifier.digest)

    @classmethod
    def from_state(cls, value: dict) -> "LocalWebAuth":
        if set(value) != {"version", "users", "roles"} or type(value["version"]) is not int or value["version"] != 2:
            raise ValueError("Invalid accounts")
        users, roles = value["users"], value["roles"]
        if (not isinstance(users, dict) or not 1 <= len(users) <= 100 or "archive" not in users
                or not isinstance(roles, dict) or not 1 <= len(roles) <= 50 or "administrator" not in roles):
            raise ValueError("Invalid accounts")
        for key, role in roles.items():
            if (not isinstance(key, str) or not re.fullmatch(r"[a-z0-9-]{1,64}", key)
                    or not isinstance(role, dict) or set(role) != {"name", "permissions"}
                    or not isinstance(role["name"], str) or not 1 <= len(role["name"]) <= 64
                    or not isinstance(role["permissions"], list)
                    or any(not isinstance(permission, str) or permission not in PERMISSIONS
                           for permission in role["permissions"])
                    or "read" not in role["permissions"]
                    or ("access" in role["permissions"] and key != "administrator")):
                raise ValueError("Invalid roles")
        if set(roles["administrator"]["permissions"]) != set(PERMISSIONS):
            raise ValueError("Invalid Administrator")
        accounts = {}
        for name, user in users.items():
            if (not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,63}", name)
                    or not isinstance(user, dict) or set(user) != {"salt", "digest", "role", "enabled"}
                    or not isinstance(user["salt"], str) or not isinstance(user["digest"], str)
                    or not isinstance(user["role"], str) or user["role"] not in roles
                    or type(user["enabled"]) is not bool):
                raise ValueError("Invalid user")
            salt, digest = bytes.fromhex(user["salt"]), bytes.fromhex(user["digest"])
            if len(salt) != 32 or len(digest) != 32:
                raise ValueError("Invalid verifier")
            accounts[name] = {"verifier": PasswordVerifier(salt, digest),
                              "role": user["role"], "enabled": user["enabled"]}
        if not any(user["enabled"] and user["role"] == "administrator" for user in accounts.values()):
            raise ValueError("No enabled Administrator")
        auth = cls(accounts["archive"]["verifier"].salt, accounts["archive"]["verifier"].digest)
        auth._users, auth._roles = accounts, roles
        return auth

    def _identity(self, username: str) -> Identity | None:
        user = self._users.get(username)
        if user is None or not user["enabled"]:
            return None
        return Identity(username, user["role"], frozenset(self._roles[user["role"]]["permissions"]))

    def _check_password(self, username: str, password: str) -> bool:
        user = self._users.get(username)
        verifier = user["verifier"] if user else self._dummy
        encoded = base64.b64encode(b"archive:" + password.encode("utf-8")).decode("ascii")
        valid = verifier.authorized("Basic " + encoded)
        return bool(valid and user and user["enabled"])

    def identity(self, header: str | None) -> Identity | None:
        if not header or len(header) > 8192:
            return None
        scheme, separator, value = header.partition(" ")
        if not separator:
            return None
        with self._lock:
            if scheme.casefold() == "bearer":
                now = monotonic()
                session = self._sessions.get(value)
                if session is None:
                    return None
                if now - session.created >= 8 * 3600 or now - session.used >= 30 * 60:
                    del self._sessions[value]
                    return None
                session.used = now
                return self._identity(session.username)
            if scheme.casefold() == "basic":
                try:
                    credentials = base64.b64decode(value, validate=True).decode("utf-8")
                except (ValueError, UnicodeDecodeError):
                    return None
                username, separator, password = credentials.partition(":")
                if separator and self._check_password(username, password):
                    return self._identity(username)
        return None

    def authorized(self, header: str | None) -> bool:
        return self.identity(header) is not None

    def account(self, identity: Identity) -> dict:
        with self._lock:
            current = self._identity(identity.username)
            if current is None:
                raise LoginError("Sign in again.")
            return current.public(self._roles)

    def login(self, payload: dict) -> dict:
        if (not isinstance(payload, dict) or set(payload) != {"username", "password"}
                or not isinstance(payload["username"], str)
                or not isinstance(payload["password"], str)
                or len(payload["username"]) > 64 or len(payload["password"]) > 1024):
            raise LoginError("Invalid username or password.")
        username = payload["username"].strip().lower()
        with self._lock:
            if not self._check_password(username, payload["password"]):
                raise LoginError("Invalid username or password.")
            now = monotonic()
            self._sessions = {
                token: session for token, session in self._sessions.items()
                if now - session.created < 8 * 3600 and now - session.used < 30 * 60
            }
            if len(self._sessions) >= 256:
                raise DocumentQueryError("Too many local sessions. Sign out of an existing session first.")
            token = secrets.token_urlsafe(32)
            self._sessions[token] = Session(username, now, now)
            identity = self._identity(username)
            if identity is None:
                raise LoginError("Invalid username or password.")
            return {"token": token, "account": identity.public(self._roles)}

    def logout(self, header: str | None) -> None:
        with self._lock:
            if header and header.casefold().startswith("bearer "):
                self._sessions.pop(header.partition(" ")[2], None)

    def _persist(self, users: dict, roles: dict, *, exclusive: bool = False) -> None:
        if self._path is None:
            return
        state = {"version": 2, "roles": roles, "users": {
            name: {"salt": user["verifier"].salt.hex(), "digest": user["verifier"].digest.hex(),
                   "role": user["role"], "enabled": user["enabled"]}
            for name, user in users.items()
        }}
        raw = json.dumps(state, ensure_ascii=True).encode("utf-8")
        if len(raw) > 65536:
            raise DocumentQueryError("Local account storage limit reached.")
        path = self._path if exclusive else self._path.with_name(
            self._path.name + ".tmp-" + secrets.token_hex(16))
        created = False
        try:
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                                 | getattr(os, "O_NOFOLLOW", 0), 0o600)
            created = True
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            if not exclusive:
                os.replace(path, self._path)
        except OSError as error:
            raise DocumentQueryError("Could not save local account changes. No changes were applied.") from error
        finally:
            if created and path != self._path and path.exists():
                path.unlink()

    def _commit(self, users: dict, roles: dict, revoked: str | None = None) -> None:
        self._persist(users, roles)
        self._users, self._roles = users, roles
        if revoked:
            self._sessions = {token: session for token, session in self._sessions.items()
                              if session.username != revoked}

    def access(self, identity: Identity) -> dict:
        with self._lock:
            current = self._identity(identity.username)
            if current is None or current.role != "administrator":
                raise DocumentQueryError("Administrator access is required.")
            return {
                "users": [{"username": name, "role": user["role"], "enabled": user["enabled"]}
                          for name, user in sorted(self._users.items())],
                "roles": [{"id": key, **role} for key, role in self._roles.items()],
                "permissions": PERMISSIONS,
            }

    def change_password(self, identity: Identity, payload: dict) -> None:
        if (not isinstance(payload, dict) or set(payload) != {"current_password", "new_password"}
                or not all(isinstance(value, str) for value in payload.values())):
            raise DocumentQueryError("Enter the current and new passwords.")
        with self._lock:
            if not self._check_password(identity.username, payload["current_password"]):
                raise LoginError("Current password is incorrect.")
            users = dict(self._users)
            users[identity.username] = {**users[identity.username],
                                       "verifier": PasswordVerifier.from_password(payload["new_password"])}
            self._commit(users, self._roles, identity.username)

    def manage(self, identity: Identity, payload: dict) -> dict:
        with self._lock:
            self.access(identity)
            if not isinstance(payload, dict):
                raise DocumentQueryError("Invalid account-management request.")
            action = payload.get("action")
            fields = {
                "create_role": {"action", "name", "permissions"},
                "update_role": {"action", "role", "name", "permissions"},
                "delete_role": {"action", "role"},
                "create_user": {"action", "username", "password", "role"},
                "update_user": {"action", "username", "role", "enabled"},
                "reset_password": {"action", "username", "password"},
            }
            if not isinstance(action, str) or action not in fields or set(payload) != fields[action]:
                raise DocumentQueryError("Invalid account-management request.")
            users, roles = dict(self._users), dict(self._roles)
            revoked = None
            if action in ("create_role", "update_role"):
                name, permissions = payload["name"], payload["permissions"]
                if (not isinstance(name, str) or not 1 <= len(name.strip()) <= 64
                        or not isinstance(permissions, list)
                        or any(not isinstance(value, str) or value not in PERMISSIONS for value in permissions)
                        or "read" not in permissions or "access" in permissions):
                    raise DocumentQueryError("Roles require a name and document access; only Administrators manage access.")
                key = payload.get("role") if action == "update_role" else secrets.token_hex(8)
                if not isinstance(key, str) or (action == "update_role" and key not in roles):
                    raise DocumentQueryError("Select an existing role.")
                if key == "administrator":
                    raise DocumentQueryError("The Administrator role cannot be changed.")
                if any(value["name"].casefold() == name.strip().casefold()
                       for role_id, value in roles.items() if role_id != key):
                    raise DocumentQueryError("A role with that name already exists.")
                if action == "create_role" and len(roles) >= 50:
                    raise DocumentQueryError("The local role limit has been reached.")
                roles[key] = {"name": name.strip(), "permissions": sorted(set(permissions))}
            elif action == "delete_role":
                key = payload["role"]
                if not isinstance(key, str) or key not in roles or key == "administrator":
                    raise DocumentQueryError("Select a non-Administrator role.")
                if any(user["role"] == key for user in users.values()):
                    raise DocumentQueryError("Reassign users before deleting their role.")
                del roles[key]
            else:
                username = payload["username"]
                if (not isinstance(username, str)
                        or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,63}", username)):
                    raise DocumentQueryError("Use a lowercase local username: letters, numbers, dots, hyphens, or underscores.")
                if action == "create_user":
                    if username in users or len(users) >= 100:
                        raise DocumentQueryError("Username already exists or the local user limit has been reached.")
                    role = payload["role"]
                    if not isinstance(role, str) or role not in roles or not isinstance(payload["password"], str):
                        raise DocumentQueryError("Select a role and enter a password.")
                    users[username] = {"verifier": PasswordVerifier.from_password(payload["password"]),
                                       "role": role, "enabled": True}
                else:
                    if username not in users:
                        raise DocumentQueryError("Select an existing user.")
                    user = dict(users[username])
                    if action == "update_user":
                        role, enabled = payload["role"], payload["enabled"]
                        if not isinstance(role, str) or role not in roles or type(enabled) is not bool:
                            raise DocumentQueryError("Select a role and account status.")
                        user.update(role=role, enabled=enabled)
                    else:
                        if not isinstance(payload["password"], str):
                            raise DocumentQueryError("Enter a new password.")
                        user["verifier"] = PasswordVerifier.from_password(payload["password"])
                    users[username] = user
                    revoked = username
            if not any(user["enabled"] and user["role"] == "administrator" for user in users.values()):
                raise DocumentQueryError("Keep at least one enabled Administrator.")
            self._commit(users, roles, revoked)
            if revoked == identity.username:
                return {"signed_out": True}
            current = self._identity(identity.username)
            return self.access(current) if current and current.role == "administrator" else {"signed_out": True}


def _prompt_password() -> str:
    if sys.platform == "darwin":
        values = []
        for prompt in (
            "Create a local Archive It password (12 or more characters). Your browser login name is archive.",
            "Confirm your local Archive It password.",
        ):
            script = f'text returned of (display dialog "{prompt}" default answer "" with hidden answer)'
            try:
                result = subprocess.run(
                    ["/usr/bin/osascript", "-e", script], capture_output=True, text=True,
                    timeout=600, check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as error:
                raise DocumentQueryError("Could not complete local password setup. The browser UI was not started.") from error
            if result.returncode:
                raise DocumentQueryError("Local password setup cancelled or failed. The browser UI was not started.")
            values.append(result.stdout.removesuffix("\n"))
    else:
        if not sys.stdin.isatty():
            raise DocumentQueryError(
                "Start the web command once in an interactive terminal to set its local password. "
                "The browser UI was not started."
            )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                values = [getpass.getpass("Create local Archive It password (login name: archive): "),
                          getpass.getpass("Confirm local Archive It password: ")]
        except (EOFError, KeyboardInterrupt, getpass.GetPassWarning, OSError) as error:
            raise DocumentQueryError(
                "Secure local password setup cancelled or unavailable. The browser UI was not started."
            ) from error
    if values[0] != values[1]:
        raise DocumentQueryError("Passwords did not match. The browser UI was not started.")
    return values[0]


def load_web_auth(database: Path) -> LocalWebAuth:
    path = database.with_name(database.name + ".web-auth.json")
    flags = getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, os.O_RDONLY | flags | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        auth = LocalWebAuth.from_password(_prompt_password())
        auth._path = path
        auth._persist(auth._users, auth._roles, exclusive=True)
        return auth
    except OSError as error:
        raise DocumentQueryError("Cannot safely open the local password verifier. The browser UI was not started.") from error
    try:
        info = os.fstat(descriptor)
        if (not stat.S_ISREG(info.st_mode) or (os.name == "posix" and (
                info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077))):
            raise DocumentQueryError("The local password verifier must be an owner-only regular file.")
        raw = os.read(descriptor, 65537)
    except OSError as error:
        raise DocumentQueryError(
            "Could not read the local password verifier. The browser UI was not started."
        ) from error
    finally:
        os.close(descriptor)
    try:
        value = json.loads(raw)
        if len(raw) > 65536 or not isinstance(value, dict):
            raise ValueError("Invalid verifier")
        if value.get("version") == 2:
            auth = LocalWebAuth.from_state(value)
            auth._path = path
            return auth
        if (len(raw) > 1024
                or set(value) != {"version", "salt", "digest"} or value["version"] != 1
                or type(value["version"]) is not int
                or not isinstance(value["salt"], str) or not isinstance(value["digest"], str)):
            raise ValueError("Invalid verifier")
        salt, digest = bytes.fromhex(value["salt"]), bytes.fromhex(value["digest"])
        if len(salt) != 32 or len(digest) != 32:
            raise ValueError("Invalid verifier")
    except (ValueError, TypeError) as error:
        raise DocumentQueryError("The local password verifier is invalid. The browser UI was not started.") from error
    auth = LocalWebAuth(salt, digest)
    auth._path = path
    auth._persist(auth._users, auth._roles)
    return auth
