"""Tests for single-user authentication (`ml_researcher/auth.py`, `app_pages/login.py`, `start.py`)."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

import start
from ml_researcher import auth, config

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def auth_env(tmp_path, monkeypatch):
    lock_file = tmp_path / "auth_lockout.json"
    monkeypatch.setattr(auth, "LOCKOUT_FILE", lock_file)
    monkeypatch.setattr(config, "APP_PASSWORD_HASH", "")
    monkeypatch.setattr(config, "AUTH_MAX_ATTEMPTS", 5)
    monkeypatch.setattr(config, "AUTH_LOCKOUT_SECONDS", 300)
    return lock_file


def test_scrypt_hash_verify_and_bounds(auth_env):
    with pytest.raises(ValueError, match="at least"):
        auth.hash_password("short")
    h1 = auth.hash_password("correct-horse-battery")
    h2 = auth.hash_password("correct-horse-battery")
    assert h1 != h2                                                 # random per-password salt
    assert h1.startswith("scrypt$32768$8$1$")
    assert auth.is_valid_hash(h1)
    assert auth.verify_password("correct-horse-battery", h1)
    assert not auth.verify_password("wrong-password-1234", h1)
    assert not auth.verify_password("", h1)
    # Malformed / unsafe work-factor hashes are rejected
    for bad in ("", "plain", "scrypt$1024$8$1$aa$bb", "scrypt$1048576$8$1$aa$bb", "scrypt$32768$8$1$short$dk"):
        assert not auth.is_valid_hash(bad)
        assert not auth.verify_password("anything", bad)


def test_activation_policy_localhost_vs_network(auth_env, monkeypatch):
    # Empty hash: optional on loopback, fail-closed on non-loopback
    for addr in ("", "localhost", "127.0.0.1", "::1"):
        assert auth.auth_state(addr) == "disabled"
    for addr in ("0.0.0.0", "192.168.1.50", "example.com"):
        assert auth.auth_state(addr) == "misconfigured"

    # Malformed hash: fail-closed everywhere
    monkeypatch.setattr(config, "APP_PASSWORD_HASH", "not-a-valid-hash")
    assert auth.auth_state("localhost") == "misconfigured"
    assert auth.auth_state("0.0.0.0") == "misconfigured"

    # Valid hash: required everywhere
    valid = auth.hash_password("strong-passphrase-2026")
    monkeypatch.setattr(config, "APP_PASSWORD_HASH", valid)
    assert auth.auth_state("localhost") == "required"
    assert auth.auth_state("0.0.0.0") == "required"


def test_start_blocks_non_loopback_without_password(auth_env, monkeypatch):
    monkeypatch.delenv("STREAMLIT_SERVER_ADDRESS", raising=False)
    start.check_network_auth([])                                    # localhost default: allowed
    start.check_network_auth(["--server.address", "127.0.0.1"])
    with pytest.raises(SystemExit, match="refusing to bind"):
        start.check_network_auth(["--server.address", "0.0.0.0"])
    with pytest.raises(SystemExit, match="refusing to bind"):
        start.check_network_auth(["--server.address=0.0.0.0"])

    # Once a valid hash is configured, 0.0.0.0 is allowed
    monkeypatch.setattr(config, "APP_PASSWORD_HASH", auth.hash_password("network-passphrase-2026"))
    start.check_network_auth(["--server.address", "0.0.0.0"])


def test_lockout_after_max_failures_and_never_logs_password(auth_env, monkeypatch, caplog):
    secret_pw = "my-ultra-secret-passphrase-99"
    monkeypatch.setattr(config, "APP_PASSWORD_HASH", auth.hash_password(secret_pw))
    monkeypatch.setattr(config, "AUTH_MAX_ATTEMPTS", 3)
    monkeypatch.setattr(config, "AUTH_LOCKOUT_SECONDS", 120)

    with caplog.at_level(logging.INFO, logger="ml_researcher.auth"):
        ok1, msg1 = auth.authenticate("bad-guess-one")
        assert not ok1 and "2 attempts remaining" in msg1
        ok2, msg2 = auth.authenticate("bad-guess-two")
        assert not ok2 and "1 attempt remaining" in msg2
        ok3, msg3 = auth.authenticate("bad-guess-three")
        assert not ok3 and "locked" in msg3.lower()

        # Even the correct password is blocked during active lockout
        ok4, msg4 = auth.authenticate(secret_pw)
        assert not ok4 and "Too many failed attempts" in msg4

        # After lockout clears, correct password succeeds and resets failures
        auth.clear_failures()
        ok5, msg5 = auth.authenticate(secret_pw)
        assert ok5 and msg5 == ""

    full_log = "\n".join(f"{r.getMessage()} {getattr(r, 'json_fields', '')}" for r in caplog.records)
    assert secret_pw not in full_log
    assert "bad-guess" not in full_log


def test_ui_login_gate_sign_in_sign_out_and_hash_rotation(auth_env, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import app_pages.login as login_mod
    import app_pages.shared as shared
    from ml_researcher import lab, lab_sandbox, memory, vectordb

    pw = "research-passphrase-2026"
    pw_hash = auth.hash_password(pw)
    monkeypatch.setattr(config, "APP_PASSWORD_HASH", pw_hash)
    monkeypatch.setattr(shared, "PREFS_FILE", tmp_path / "ui_prefs.json")
    monkeypatch.setattr(config, "CHECKPOINT_DB", tmp_path / "cp.sqlite")
    monkeypatch.setattr(shared, "CHECKPOINT_DB", tmp_path / "cp.sqlite")
    monkeypatch.setattr(config, "STT_ENABLED", False)
    monkeypatch.setattr(vectordb, "count", lambda: 5)
    monkeypatch.setattr(vectordb, "indexed_files", lambda: {})
    monkeypatch.setattr(memory, "profile", lambda: {})
    monkeypatch.setattr(memory, "all_memories", lambda: [])
    monkeypatch.setattr(lab, "_conn", lab.connect(tmp_path / "lab.sqlite"))
    monkeypatch.setattr(lab_sandbox, "sandbox_ready", lambda t=None: (True, "ok"))
    shared.backend.clear()

    try:
        # 1) Unauthenticated visit to ui.py shows Sign in form and hides chat/sidebar
        at = AppTest.from_file(str(ROOT / "ui.py"), default_timeout=45).run()
        assert not at.exception
        assert any("Sign in" in s.value for s in at.subheader)
        assert len(at.chat_input) == 0

        # 2) Direct page load of app_pages/digest.py is also blocked
        at_direct = AppTest.from_file(str(ROOT / "app_pages" / "digest.py"), default_timeout=30).run()
        assert not at_direct.exception
        assert any("Sign in" in s.value for s in at_direct.subheader)

        # 3) Wrong password keeps app locked
        at.text_input[0].input("wrong-password-attempt")
        at.button[0].click().run()
        assert any("Incorrect password" in e.value for e in at.error)
        assert len(at.chat_input) == 0

        # 4) Correct password unlocks app and shows Sign out button
        at.text_input[0].input(pw)
        at.button[0].click().run()
        assert not at.exception
        assert len(at.chat_input) == 1
        sign_out_btn = next(b for b in at.sidebar.button if "Sign out" in b.label)

        # 5) Clicking Sign out re-locks immediately
        sign_out_btn.click().run()
        assert any("Sign in" in s.value for s in at.subheader)
        assert len(at.chat_input) == 0

        # 6) Sign in again, then rotate APP_PASSWORD_HASH -> existing session is invalidated
        at.text_input[0].input(pw)
        at.button[0].click().run()
        assert len(at.chat_input) == 1
        monkeypatch.setattr(config, "APP_PASSWORD_HASH", auth.hash_password("rotated-new-passphrase"))
        at.run()
        assert any("Sign in" in s.value for s in at.subheader)
        assert len(at.chat_input) == 0

        # 7) Non-loopback address without APP_PASSWORD_HASH fails closed in UI
        monkeypatch.setattr(config, "APP_PASSWORD_HASH", "")
        monkeypatch.setattr(login_mod, "_bound_address", lambda: "0.0.0.0")
        at_net = AppTest.from_file(str(ROOT / "ui.py"), default_timeout=30).run()
        assert any("Refused unauthenticated network access" in e.value for e in at_net.error)
        assert len(at_net.chat_input) == 0
    finally:
        shared.backend.clear()
