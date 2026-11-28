"""Simple user accounts: sign up, log in, delete account.

Passwords are never stored. We store a random salt and a PBKDF2 hash
(built into Python), so even the database file does not reveal passwords.
"""
import hashlib
import hmac
import os
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from history import connect

USERNAME_PATTERN = re.compile(r"^[a-z0-9_.-]{3,30}$")
MIN_PASSWORD_LENGTH = 6
MAX_PASSWORD_LENGTH = 200
ITERATIONS = 200_000


def normalize(username):
    return (username or "").strip().lower()


def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)


def create_user(username, password):
    """Returns (ok, message)."""
    name = normalize(username)
    password = password or ""
    if not USERNAME_PATTERN.match(name):
        return False, "Username must be 3 to 30 characters: letters, numbers, dot, dash or underscore."
    if len(password) < MIN_PASSWORD_LENGTH:
        return False, f"Password must be at least {MIN_PASSWORD_LENGTH} characters."
    if len(password) > MAX_PASSWORD_LENGTH:
        return False, "Password is too long."

    salt = os.urandom(16)
    try:
        with closing(connect()) as conn:
            with conn:
                conn.execute(
                    "INSERT INTO users (username, salt, password_hash, created_at) VALUES (?, ?, ?, ?)",
                    (
                        name,
                        salt.hex(),
                        _hash(password, salt).hex(),
                        datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    ),
                )
    except sqlite3.IntegrityError:
        return False, "That username is already taken. Please choose another."
    return True, "Account created."


def verify_user(username, password):
    """Returns (ok, message). The message is the same for 'no such user' and 'wrong password'."""
    name = normalize(username)
    password = (password or "")[:MAX_PASSWORD_LENGTH]
    with closing(connect()) as conn:
        row = conn.execute(
            "SELECT salt, password_hash FROM users WHERE username = ?", (name,)
        ).fetchone()
    if row is None:
        _hash(password, b"0" * 16)  # same work as a real check, so timing does not reveal who exists
        return False, "Wrong username or password."
    expected = bytes.fromhex(row["password_hash"])
    actual = _hash(password, bytes.fromhex(row["salt"]))
    if hmac.compare_digest(expected, actual):
        return True, "Logged in."
    return False, "Wrong username or password."


def delete_account(username):
    """Deletes the user and all their saved scans."""
    name = normalize(username)
    with closing(connect()) as conn:
        with conn:
            conn.execute("DELETE FROM scans WHERE uid = ?", (name,))
            conn.execute("DELETE FROM users WHERE username = ?", (name,))