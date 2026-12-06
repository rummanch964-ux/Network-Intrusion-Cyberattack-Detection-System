"""User authentication (PBKDF2-HMAC-SHA256) and per-user scan history for AegisFlow."""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from datetime import datetime
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
USERS_FILE = DATA_DIR / "users.json"
HISTORY_FILE = DATA_DIR / "scan_history.json"

DEFAULT_USERS = [
    ("rummanch964@gmail.com", "Admin@123", "Muhammad Rumman"),
    ("analyst@aegisflow.io", "Analyst@123", "SOC Analyst"),
]


def _hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return salt, dk.hex()


def _load_users() -> dict:
    if not USERS_FILE.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        users = {}
        for email, pwd, name in DEFAULT_USERS:
            salt, digest = _hash_password(pwd)
            users[email] = {
                "email": email,
                "full_name": name,
                "salt": salt,
                "password_hash": digest,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }
        USERS_FILE.write_text(json.dumps(users, indent=2), encoding="utf-8")
        return users
    return json.loads(USERS_FILE.read_text(encoding="utf-8"))


def _save_users(users: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    USERS_FILE.write_text(json.dumps(users, indent=2), encoding="utf-8")


def authenticate(email: str, password: str) -> dict | None:
    users = _load_users()
    key = email.strip().lower()
    user = users.get(key)
    if not user:
        return None
    _, digest = _hash_password(password, user["salt"])
    if not hmac.compare_digest(digest, user["password_hash"]):
        return None
    return {"email": user["email"], "full_name": user["full_name"]}


def register_user(email: str, password: str, full_name: str) -> tuple[bool, str, dict | None]:
    key = email.strip().lower()
    if "@" not in key or "." not in key:
        return False, "Please enter a valid email address.", None
    if len(password) < 6:
        return False, "Password must be at least 6 characters.", None
    if not full_name.strip():
        return False, "Full name is required.", None
    users = _load_users()
    if key in users:
        return False, "An account with this email already exists.", None
    salt, digest = _hash_password(password)
    users[key] = {
        "email": key,
        "full_name": full_name.strip(),
        "salt": salt,
        "password_hash": digest,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    _save_users(users)
    return True, "Account created successfully.", {"email": key, "full_name": full_name.strip()}


# ----------------------------------------------------------------------------
# Scan history per user
# ----------------------------------------------------------------------------
def _load_history() -> dict:
    if not HISTORY_FILE.exists():
        return {}
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_history(data: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def get_user_history(email: str) -> list[dict]:
    return _load_history().get(email.strip().lower(), [])


def add_history_entry(email: str, entry: dict) -> list[dict]:
    all_h = _load_history()
    key = email.strip().lower()
    items = all_h.get(key, [])
    items.insert(0, entry)
    all_h[key] = items[:100]
    _save_history(all_h)
    return all_h[key]


def clear_user_history(email: str) -> None:
    all_h = _load_history()
    all_h[email.strip().lower()] = []
    _save_history(all_h)
