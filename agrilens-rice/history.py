"""Saves every scan so a farmer can look back at it later.

Uses SQLite, which is built into Python, so there is nothing extra to install.
Each visitor gets a private random id (kept in the page address), and every
function below only touches the rows that belong to that id.
"""
import csv
import io
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image

DB_PATH = Path(__file__).parent / "data" / "history.db"
MAX_PER_USER = 50  # keep only the latest 50 scans per visitor
SRI_LANKA_TIME = timezone(timedelta(hours=5, minutes=30))


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE IF NOT EXISTS scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uid TEXT NOT NULL,
            created_at TEXT NOT NULL,
            language TEXT,
            tier TEXT,
            label TEXT,
            title TEXT,
            confidence TEXT,
            symptoms TEXT,
            advice TEXT,
            source TEXT,
            thumbnail BLOB
        )"""
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_scans_uid ON scans (uid, id)")
    return conn


def make_thumbnail(image_bytes, size=256):
    """A small JPEG copy of the photo, so the history stays light."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img.thumbnail((size, size))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=70)
    return buffer.getvalue()


def add_scan(uid, record, image_bytes, max_per_user=MAX_PER_USER):
    """Save one result. `record` is a dict with the keys used below."""
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_connect()) as conn:
        with conn:  # commits on success, rolls back on error
            conn.execute(
                """INSERT INTO scans
                   (uid, created_at, language, tier, label, title, confidence,
                    symptoms, advice, source, thumbnail)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    uid,
                    created_at,
                    record.get("language", ""),
                    record.get("tier", ""),
                    record.get("label", ""),
                    record.get("title", ""),
                    record.get("confidence", ""),
                    record.get("symptoms", ""),
                    record.get("advice", ""),
                    record.get("source", ""),
                    make_thumbnail(image_bytes),
                ),
            )
            # Keep only the newest scans for this visitor.
            conn.execute(
                """DELETE FROM scans WHERE uid = ? AND id NOT IN (
                       SELECT id FROM scans WHERE uid = ? ORDER BY id DESC LIMIT ?)""",
                (uid, uid, max_per_user),
            )


def list_scans(uid, limit=MAX_PER_USER):
    """Newest first."""
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT * FROM scans WHERE uid = ? ORDER BY id DESC LIMIT ?", (uid, limit)
        ).fetchall()
    return [dict(row) for row in rows]


def delete_scans(uid):
    with closing(_connect()) as conn:
        with conn:
            conn.execute("DELETE FROM scans WHERE uid = ?", (uid,))


def format_time(iso_string):
    """Show times in Sri Lanka time, for example '02 Nov 2026, 14:30'."""
    try:
        moment = datetime.fromisoformat(iso_string).astimezone(SRI_LANKA_TIME)
        return moment.strftime("%d %b %Y, %H:%M")
    except (ValueError, TypeError):
        return str(iso_string)


def export_csv(uid):
    """CSV bytes for the download button. 'utf-8-sig' lets Excel show Sinhala and Tamil correctly."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["time (Sri Lanka)", "language", "result", "confidence", "guidance type", "what was seen", "advice", "source"])
    for scan in reversed(list_scans(uid)):
        writer.writerow(
            [
                format_time(scan["created_at"]),
                scan["language"],
                scan["title"],
                scan["confidence"],
                scan["tier"],
                scan["symptoms"],
                scan["advice"],
                scan["source"],
            ]
        )
    return buffer.getvalue().encode("utf-8-sig")