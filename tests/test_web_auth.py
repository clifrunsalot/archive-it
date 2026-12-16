import base64
import json
import os
import warnings
from unittest.mock import Mock

import pytest

import web_auth
from document_library import DocumentQueryError

PASSWORD = "synthetic-local-passphrase"


def header(password=PASSWORD, username="archive"):
    return "Basic " + base64.b64encode(f"{username}:{password}".encode()).decode()


def test_password_verifier_accepts_only_valid_credentials():
    auth = web_auth.LocalWebAuth.from_password(PASSWORD)
    assert not auth.authorized(None)
    assert not auth.authorized("Basic malformed!")
    assert not auth.authorized(header(username="someone-else"))
    assert auth.authorized(header())
    assert not auth.authorized(header(password="synthetic-wrong-passphrase"))
    assert auth.authorized(header())


def test_setup_stores_only_an_owner_protected_verifier_and_reuses_it(tmp_path, monkeypatch):
    database = tmp_path / "archive.sqlite3"
    prompt = lambda: PASSWORD
    monkeypatch.setattr(web_auth, "_prompt_password", prompt)
    first = web_auth.load_web_auth(database)
    path = database.with_name(database.name + ".web-auth.json")
    assert PASSWORD not in path.read_text()
    if os.name == "posix":
        assert path.stat().st_mode & 0o077 == 0
    monkeypatch.setattr(web_auth, "_prompt_password", lambda: pytest.fail("Must not prompt again."))
    second = web_auth.load_web_auth(database)
    assert first.salt == second.salt
    assert second.authorized(header())


def test_invalid_or_readable_by_others_verifier_fails_closed(tmp_path):
    database = tmp_path / "archive.sqlite3"
    path = database.with_name(database.name + ".web-auth.json")
    path.write_text(json.dumps({"version": 1, "salt": "bad", "digest": "bad"}))
    path.chmod(0o600)
    with pytest.raises(DocumentQueryError, match="invalid"):
        web_auth.load_web_auth(database)
    if os.name == "posix":
        path.chmod(0o644)
        with pytest.raises(DocumentQueryError, match="owner-only"):
            web_auth.load_web_auth(database)


@pytest.mark.skipif(os.name != "posix", reason="POSIX ownership and symlink protection")
def test_password_setup_does_not_follow_a_verifier_symlink(tmp_path):
    database = tmp_path / "archive.sqlite3"
    target = tmp_path / "other.json"
    target.write_text("Do not read or overwrite this.")
    database.with_name(database.name + ".web-auth.json").symlink_to(target)
    with pytest.raises(DocumentQueryError, match="safely open"):
        web_auth.load_web_auth(database)
    assert target.read_text() == "Do not read or overwrite this."


@pytest.mark.parametrize("failure", ["eof", "interrupt", "echo"])
def test_non_mac_setup_refuses_cancelled_or_echoed_input(monkeypatch, failure):
    monkeypatch.setattr(web_auth.sys, "platform", "linux")
    monkeypatch.setattr(web_auth.sys, "stdin", Mock(isatty=Mock(return_value=True)))

    def prompt(message):
        if failure == "echo":
            warnings.warn("Synthetic echo unavailable", web_auth.getpass.GetPassWarning)
            return PASSWORD
        raise EOFError() if failure == "eof" else KeyboardInterrupt()

    monkeypatch.setattr(web_auth.getpass, "getpass", prompt)
    with pytest.raises(DocumentQueryError, match="cancelled or unavailable"):
        web_auth._prompt_password()


def administrator(auth):
    identity = auth.identity(header())
    assert identity is not None
    return identity


def test_login_sessions_expire_and_logout_revokes_them(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(web_auth, "monotonic", lambda: clock[0])
    auth = web_auth.LocalWebAuth.from_password(PASSWORD)
    first = auth.login({"username": "archive", "password": PASSWORD})["token"]
    second = auth.login({"username": "archive", "password": PASSWORD})["token"]
    assert first != second
    auth.logout("Bearer " + first)
    assert auth.identity("Bearer " + first) is None
    assert auth.identity("Bearer " + second) is not None
    clock[0] += 31 * 60
    assert auth.identity("Bearer " + second) is None


def test_custom_roles_and_users_persist_without_passwords(tmp_path, monkeypatch):
    database = tmp_path / "archive.sqlite3"
    monkeypatch.setattr(web_auth, "_prompt_password", lambda: PASSWORD)
    auth = web_auth.load_web_auth(database)
    admin = administrator(auth)
    result = auth.manage(admin, {"action": "create_role", "name": "Preparation only",
                                "permissions": ["read", "prepare"]})
    role = next(role["id"] for role in result["roles"] if role["name"] == "Preparation only")
    auth.manage(admin, {"action": "create_user", "username": "preparer",
                       "password": PASSWORD, "role": role})
    loaded = web_auth.load_web_auth(database)
    token = loaded.login({"username": "preparer", "password": PASSWORD})["token"]
    identity = loaded.identity("Bearer " + token)
    assert identity is not None
    assert identity.permissions == frozenset({"read", "prepare"})
    with pytest.raises(DocumentQueryError, match="Administrator"):
        loaded.access(identity)
    assert PASSWORD not in database.with_name(database.name + ".web-auth.json").read_text()


@pytest.mark.parametrize("payload", [
    {"action": "update_user", "username": "archive", "role": "reader", "enabled": True},
    {"action": "update_user", "username": "archive", "role": "administrator", "enabled": False},
    {"action": "update_role", "role": "administrator", "name": "Reduced", "permissions": ["read"]},
    {"action": "create_role", "name": "Escalated", "permissions": ["read", "access"]},
])
def test_access_changes_cannot_remove_last_admin_or_create_privileged_custom_roles(payload):
    auth = web_auth.LocalWebAuth.from_password(PASSWORD)
    with pytest.raises(DocumentQueryError):
        auth.manage(administrator(auth), payload)
    assert auth.account(administrator(auth))["role"] == "administrator"


def test_disabling_user_and_resetting_password_revoke_sessions():
    auth = web_auth.LocalWebAuth.from_password(PASSWORD)
    admin = administrator(auth)
    auth.manage(admin, {"action": "create_user", "username": "reader",
                       "password": PASSWORD, "role": "reader"})
    token = auth.login({"username": "reader", "password": PASSWORD})["token"]
    auth.manage(admin, {"action": "reset_password", "username": "reader",
                       "password": "synthetic-new-passphrase"})
    assert auth.identity("Bearer " + token) is None
    token = auth.login({"username": "reader", "password": "synthetic-new-passphrase"})["token"]
    auth.manage(admin, {"action": "update_user", "username": "reader", "role": "reader", "enabled": False})
    assert auth.identity("Bearer " + token) is None


def test_self_password_change_requires_current_password_and_revokes_all_sessions():
    auth = web_auth.LocalWebAuth.from_password(PASSWORD)
    token = auth.login({"username": "archive", "password": PASSWORD})["token"]
    admin = administrator(auth)
    with pytest.raises(web_auth.LoginError):
        auth.change_password(admin, {"current_password": "synthetic-wrong-password",
                                     "new_password": "synthetic-new-passphrase"})
    auth.change_password(admin, {"current_password": PASSWORD,
                                 "new_password": "synthetic-new-passphrase"})
    assert auth.identity("Bearer " + token) is None
    assert auth.login({"username": "archive", "password": "synthetic-new-passphrase"})["token"]


def test_failed_persistence_keeps_previous_accounts_and_cleans_temporary_file(tmp_path, monkeypatch):
    database = tmp_path / "archive.sqlite3"
    monkeypatch.setattr(web_auth, "_prompt_password", lambda: PASSWORD)
    auth = web_auth.load_web_auth(database)
    admin = administrator(auth)
    before = auth.access(admin)
    monkeypatch.setattr(web_auth.os, "replace", Mock(side_effect=OSError("Synthetic write failure")))
    with pytest.raises(DocumentQueryError, match="No changes were applied"):
        auth.manage(admin, {"action": "create_user", "username": "reader",
                           "password": PASSWORD, "role": "reader"})
    assert auth.access(admin) == before
    assert list(tmp_path.glob("*.tmp-*")) == []


def test_legacy_single_password_migrates_to_administrator_without_reset(tmp_path):
    database = tmp_path / "archive.sqlite3"
    old = web_auth.LocalWebAuth.from_password(PASSWORD)
    path = database.with_name(database.name + ".web-auth.json")
    path.write_text(json.dumps({"version": 1, "salt": old.salt.hex(), "digest": old.digest.hex()}))
    path.chmod(0o600)
    auth = web_auth.load_web_auth(database)
    assert auth.account(administrator(auth))["role"] == "administrator"
    assert json.loads(path.read_text())["version"] == 2
