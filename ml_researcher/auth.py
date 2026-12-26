"""Single-user authentication for Residual (`APP_PASSWORD_HASH` in `.env`).

Security design:
  - Password hashing uses stdlib `hashlib.scrypt` with a 16-byte random salt (`scrypt$N$r$p$salt$dk`) and
    constant-time verification via `hmac.compare_digest` (zero external dependencies).
  - Cross-thread and cross-process brute-force lockout stored in `~/.ml_researcher/auth_lockout.json`
    under an exclusive file lock (`fcntl.flock` on POSIX): after `AUTH_MAX_ATTEMPTS` (default 5) consecutive
    failures, login is locked for `AUTH_LOCKOUT_SECONDS` (default 300 s).
  - Activation policy:
      * On loopback (`localhost`, `127.0.0.1`, `::1`): login is optional unless `APP_PASSWORD_HASH` is set.
      * Whenever `APP_PASSWORD_HASH` is set: login is required on EVERY page (and malformed hashes fail closed).
      * On any non-loopback address (e.g. `0.0.0.0` or LAN IP): login is MANDATORY — if `APP_PASSWORD_HASH` is
        empty or invalid, the app refuses to serve (fail closed).
  - Sessions live strictly in Streamlit's server-side per-tab `st.session_state` (no client cookies to steal),
    bound to a fingerprint of the configured hash so rotating `APP_PASSWORD_HASH` invalidates active sessions.

CLI:
    python -m ml_researcher.auth set-password   # interactive password prompt -> prints APP_PASSWORD_HASH line
    python -m ml_researcher.auth status         # shows whether login is enabled and lockout status
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import getpass
import hashlib
import hmac
import json
import logging
import os
import secrets
import sys
import threading
import time
from typing import Literal

from . import config

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX
    fcntl = None

log = logging.getLogger("ml_researcher.auth")

LOCKOUT_FILE = config.DATA_DIR / "auth_lockout.json"
MIN_PASSWORD_LEN = 10
MAX_PASSWORD_LEN = 256

# scrypt parameters: N=32768 (32 MiB RAM), r=8, p=1, 32-byte derived key (~60-120 ms on CPU)
SCRYPT_N = 1 << 15
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32
SCRYPT_MAXMEM = 64 * 1024 * 1024

_LOOPBACK_HOSTS = frozenset({"", "localhost", "127.0.0.1", "::1", "[::1]"})
_lock = threading.Lock()


def configured_hash() -> str:
    """Current `APP_PASSWORD_HASH` from config/env (trimmed)."""
    return (config.APP_PASSWORD_HASH or "").strip()


def hash_fingerprint(stored_hash: str | None = None) -> str:
    """Short non-secret digest identifying the active hash (invalidates sessions if password is rotated)."""
    h = configured_hash() if stored_hash is None else (stored_hash or "").strip()
    return hashlib.sha256(h.encode("utf-8")).hexdigest()[:16] if h else ""


def is_loopback_address(address: str | None) -> bool:
    """True only when `address` binds strictly to this computer (localhost / 127.0.0.1 / ::1)."""
    addr = (address or "").strip().lower()
    return addr in _LOOPBACK_HOSTS


def hash_password(password: str) -> str:
    """Hash a password with scrypt and a fresh 16-byte CSPRNG salt."""
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LEN:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LEN} characters long.")
    if len(password) > MAX_PASSWORD_LEN:
        raise ValueError(f"Password must be at most {MAX_PASSWORD_LEN} characters long.")
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        maxmem=SCRYPT_MAXMEM,
        dklen=SCRYPT_DKLEN,
    )
    salt_b64 = base64.urlsafe_b64encode(salt).decode("ascii")
    dk_b64 = base64.urlsafe_b64encode(dk).decode("ascii")
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt_b64}${dk_b64}"


def _parse_hash(stored_hash: str) -> tuple[int, int, int, bytes, bytes] | None:
    """Validate and unpack a `scrypt$N$r$p$salt$dk` string. Returns None if malformed or unsafe parameters."""
    s = (stored_hash or "").strip()
    parts = s.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return None
    try:
        n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
        salt = base64.urlsafe_b64decode(parts[4].encode("ascii"))
        dk = base64.urlsafe_b64decode(parts[5].encode("ascii"))
    except (ValueError, UnicodeEncodeError):
        return None
    # Enforce safe scrypt work factor bounds (must be power of 2, >= 2^14, <= 2^17; memory <= 64 MiB)
    if n < (1 << 14) or n > (1 << 17) or (n & (n - 1)) != 0:
        return None
    if not (1 <= r <= 16 and 1 <= p <= 4):
        return None
    if 128 * n * r > SCRYPT_MAXMEM:
        return None
    if len(salt) < 16 or len(dk) != SCRYPT_DKLEN:
        return None
    return n, r, p, salt, dk


def is_valid_hash(stored_hash: str) -> bool:
    return _parse_hash(stored_hash) is not None


def verify_password(password: str, stored_hash: str | None = None) -> bool:
    """Constant-time password verification against a stored scrypt hash. Never raises."""
    if not isinstance(password, str) or not password or len(password) > MAX_PASSWORD_LEN:
        return False
    parsed = _parse_hash(configured_hash() if stored_hash is None else stored_hash)
    if parsed is None:
        return False
    n, r, p, salt, expected = parsed
    try:
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            maxmem=SCRYPT_MAXMEM,
            dklen=len(expected),
        )
    except (ValueError, MemoryError):
        return False
    return hmac.compare_digest(actual, expected)


def auth_state(server_address: str | None = None) -> Literal["disabled", "required", "misconfigured"]:
    """Determine login requirement from `APP_PASSWORD_HASH` and the bound `server_address`."""
    raw_hash = configured_hash()
    if raw_hash:
        return "required" if is_valid_hash(raw_hash) else "misconfigured"
    if not is_loopback_address(server_address):
        return "misconfigured"
    return "disabled"


# ---------- cross-process lockout rate limiter ----------

def _update_lockout_locked(f, updater):
    f.seek(0)
    raw = f.read().strip()
    data: dict = {"failures": 0, "locked_until": 0.0}
    if raw:
        with contextlib.suppress(json.JSONDecodeError, ValueError):
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                failures = parsed.get("failures", 0)
                locked_until = parsed.get("locked_until", 0.0)
                if isinstance(failures, int) and failures >= 0:
                    data["failures"] = failures
                if isinstance(locked_until, (int, float)) and locked_until >= 0:
                    data["locked_until"] = float(locked_until)
    res = updater(data)
    f.seek(0)
    f.truncate()
    f.write(json.dumps(data, sort_keys=True))
    f.flush()
    with contextlib.suppress(OSError):
        os.fsync(f.fileno())
    return res


def _with_lockout_file(updater):
    config.private_dir(LOCKOUT_FILE.parent)
    with _lock, open(LOCKOUT_FILE, "a+", encoding="utf-8") as f:
        with contextlib.suppress(OSError):
            os.chmod(LOCKOUT_FILE, 0o600)
        if fcntl is not None:
            fcntl.flock(f, fcntl.LOCK_EX)
        try:
            return _update_lockout_locked(f, updater)
        finally:
            if fcntl is not None:
                fcntl.flock(f, fcntl.LOCK_UN)


def check_lockout(now: float | None = None) -> int:
    """Seconds remaining in an active brute-force lockout, or 0 if login attempts are allowed."""
    ts = time.time() if now is None else now
    if not LOCKOUT_FILE.exists():
        return 0

    def _check(data: dict) -> int:
        rem = data.get("locked_until", 0.0) - ts
        if rem > 0:
            return int(rem) + 1
        if data.get("locked_until", 0.0) > 0:
            data["failures"] = 0
            data["locked_until"] = 0.0
        return 0

    return _with_lockout_file(_check)


def record_failure(now: float | None = None) -> tuple[int, int]:
    """Record a failed login attempt. Returns `(attempts, lockout_remaining_seconds)`."""
    ts = time.time() if now is None else now
    max_attempts = max(1, int(config.AUTH_MAX_ATTEMPTS))
    lockout_s = max(10, int(config.AUTH_LOCKOUT_SECONDS))

    def _fail(data: dict) -> tuple[int, int]:
        if data.get("locked_until", 0.0) > ts:
            return data["failures"], int(data["locked_until"] - ts) + 1
        if data.get("locked_until", 0.0) > 0:
            data["failures"] = 0
            data["locked_until"] = 0.0
        data["failures"] = int(data.get("failures", 0)) + 1
        if data["failures"] >= max_attempts:
            data["locked_until"] = ts + lockout_s
            return data["failures"], lockout_s
        return data["failures"], 0

    return _with_lockout_file(_fail)


def clear_failures() -> None:
    if not LOCKOUT_FILE.exists():
        return

    def _clear(data: dict) -> None:
        data["failures"] = 0
        data["locked_until"] = 0.0

    _with_lockout_file(_clear)


def authenticate(password: str, stored_hash: str | None = None) -> tuple[bool, str]:
    """Verify `password` with lockout protection. Returns `(ok, user_message)`. Never logs passwords."""
    rem = check_lockout()
    if rem > 0:
        log.warning("login blocked by lockout (%ds remaining)", rem, extra={"json_fields": {
            "event": "auth_locked", "remaining_s": rem,
        }})
        return False, f"Too many failed attempts. Try again in {rem} seconds."

    if verify_password(password, stored_hash=stored_hash):
        clear_failures()
        log.info("login succeeded", extra={"json_fields": {"event": "auth_login_ok"}})
        return True, ""

    attempts, locked_for = record_failure()
    max_attempts = max(1, int(config.AUTH_MAX_ATTEMPTS))
    log.warning("login failed (attempt %d/%d)", attempts, max_attempts, extra={"json_fields": {
        "event": "auth_login_failed", "attempts": attempts, "locked_s": locked_for,
    }})
    if locked_for > 0:
        return False, f"Too many failed attempts. Login locked for {locked_for} seconds."
    left = max(0, max_attempts - attempts)
    return False, f"Incorrect password ({left} attempt{'s' if left != 1 else ''} remaining)."


# ---------- CLI ----------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ml_researcher.auth",
        description="Manage single-user password authentication for Residual.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("set-password", help="Prompt securely for a password and print an APP_PASSWORD_HASH line for .env")
    sub.add_parser("status", help="Show whether login protection is configured and lockout status")
    args = parser.parse_args(argv)

    if args.cmd == "set-password":
        pw1 = getpass.getpass(f"New password (min {MIN_PASSWORD_LEN} chars): ")
        pw2 = getpass.getpass("Confirm password: ")
        if pw1 != pw2:
            print("Error: passwords do not match.", file=sys.stderr)
            return 1
        try:
            digest = hash_password(pw1)
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        print("\nAdd this line to your .env file (keep single quotes so '$' is not expanded by shells):\n")
        print(f"APP_PASSWORD_HASH='{digest}'")
        return 0

    if args.cmd == "status":
        state = auth_state("localhost")
        net_state = auth_state("0.0.0.0")
        rem = check_lockout()
        print(f"Localhost auth : {state}")
        print(f"Network auth   : {net_state}")
        print(f"Lockout        : {'locked (' + str(rem) + 's left)' if rem else 'unlocked'}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
