"""SQLite-backed progress store.

Durability rule: the training side confirms a batch only after its
checkpoint is written. Confirmations are committed in a short transaction,
so after a restart the service resumes at exactly the first unconfirmed
batch. The image bytes themselves are never stored: they are rebuilt
deterministically from (seed, image set, batch index).

Loss reports
------------
Only confirmed batches accept losses. A report is validated as a whole and
replaces the stored values for that batch in one transaction, so a row is
always either absent or complete. Each row also pins the filenames of the
batch in generation order, which makes an add-on (加练) selection a
self-contained snapshot: one SQL statement returns every reported, confirmed
batch with both its losses and filenames.

Add-on sessions
---------------
An add-on session stores the selected image names (``selected_images``) and
the source session id. Those names are the fixed roster the deterministic
engine shuffles with the original seed and batch size, so a restart rebuilds
exactly the same batches.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id   TEXT PRIMARY KEY,
    seed         INTEGER NOT NULL,
    batch_size   INTEGER NOT NULL,
    manifest     TEXT NOT NULL,
    next_batch   INTEGER NOT NULL DEFAULT 0,
    total_batches INTEGER NOT NULL,
    -- NULL for original training sessions; for an add-on (加练) session
    -- these pin the selected image names and the source session.
    source_session_id TEXT,
    selected_images   TEXT,
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS confirmations (
    session_id  TEXT NOT NULL,
    batch_idx   INTEGER NOT NULL,
    confirmed_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (session_id, batch_idx),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);
-- One row per reported batch of an original session. Losses and filenames
-- are stored together and only written after the whole batch validated,
-- so a row is never partially updated. Filenames are in generation order
-- (the order the batch was delivered), matching the loss array.
CREATE TABLE IF NOT EXISTS batch_losses (
    session_id  TEXT NOT NULL,
    batch_idx   INTEGER NOT NULL,
    losses      TEXT NOT NULL,  -- JSON array of finite non-negative numbers
    images      TEXT NOT NULL,  -- JSON array of filenames, generation order
    reported_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (session_id, batch_idx),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);
"""

# Columns added after the original schema; they are applied to existing
# databases on startup so upgrades do not need a manual migration.
MIGRATED_COLUMNS = [
    ("sessions", "source_session_id", "TEXT"),
    ("sessions", "selected_images", "TEXT"),
]


class Store:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(db_path), check_same_thread=False, isolation_level=None
        )
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=FULL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)
            self._migrate()

    def _migrate(self) -> None:
        """Add post-v1 columns to an existing database in place."""
        for table, column, decl in MIGRATED_COLUMNS:
            cols = {
                row["name"]
                for row in self._conn.execute(f"PRAGMA table_info({table})")
            }
            if column not in cols:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")

    # ---------------------------------------------------------------- sessions

    def create_session(
        self,
        session_id: str,
        seed: int,
        batch_size: int,
        manifest: str,
        total_batches: int,
        *,
        source_session_id: str | None = None,
        selected_images: list[str] | None = None,
    ) -> bool:
        """Insert a session. Returns False if it already exists (idempotent)."""
        selected_json = (
            None
            if selected_images is None
            else json.dumps(list(selected_images), separators=(",", ":"))
        )
        with self._lock:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO sessions"
                "(session_id, seed, batch_size, manifest, next_batch,"
                " total_batches, source_session_id, selected_images)"
                " VALUES (?, ?, ?, ?, 0, ?, ?, ?)",
                (
                    session_id,
                    seed,
                    batch_size,
                    manifest,
                    total_batches,
                    source_session_id,
                    selected_json,
                ),
            )
            return cur.rowcount > 0

    def get_session(self, session_id: str) -> sqlite3.Row | None:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            )
            return cur.fetchone()

    def list_sessions(self) -> list[sqlite3.Row]:
        with self._lock:
            return list(
                self._conn.execute(
                    "SELECT * FROM sessions ORDER BY created_at, session_id"
                )
            )

    def confirm_batch(self, session_id: str, batch_idx: int) -> tuple[str, int]:
        """Record a confirmation and advance the cursor.

        Returns (status, new_next_batch).
        status is one of:
          * ``ok``       - newly confirmed, cursor advanced (possibly to end);
          * ``duplicate``- batch already confirmed, cursor untouched;
          * ``gap``      - cannot confirm a batch beyond the next one
                            (would skip unconfirmed batches), cursor untouched;
          * ``unknown``  - no such session.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT next_batch, total_batches FROM sessions"
                " WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return "unknown", -1
            next_batch = row["next_batch"]
            total = row["total_batches"]

            if batch_idx < next_batch:
                # Already confirmed. Repeated confirmations must never skip
                # batches: return the same cursor the caller already knew.
                return "duplicate", next_batch
            if batch_idx > next_batch or batch_idx >= total:
                return "gap", next_batch

            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "INSERT OR IGNORE INTO confirmations(session_id, batch_idx)"
                    " VALUES (?, ?)",
                    (session_id, batch_idx),
                )
                self._conn.execute(
                    "UPDATE sessions SET next_batch = ? WHERE session_id = ?",
                    (batch_idx + 1, session_id),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return "ok", batch_idx + 1

    def is_confirmed(self, session_id: str, batch_idx: int) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM confirmations WHERE session_id = ? AND batch_idx = ?",
                (session_id, batch_idx),
            ).fetchone()
            return row is not None

    # -------------------------------------------------------- loss reporting

    def replace_batch_losses(
        self,
        session_id: str,
        batch_idx: int,
        losses: list[float],
        images: list[str],
    ) -> None:
        """Atomically replace the stored losses for one confirmed batch.

        Re-checks the confirmation inside the transaction so a batch that
        lost its confirmation row between validation and write is never
        given losses.
        """
        losses_json = json.dumps(list(losses), separators=(",", ":"))
        images_json = json.dumps(list(images), separators=(",", ":"))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                confirmed = self._conn.execute(
                    "SELECT 1 FROM confirmations"
                    " WHERE session_id = ? AND batch_idx = ?",
                    (session_id, batch_idx),
                ).fetchone()
                if confirmed is None:  # pragma: no cover - guarded by caller
                    raise ValueError("batch is no longer confirmed")
                self._conn.execute(
                    "INSERT INTO batch_losses(session_id, batch_idx, losses, images)"
                    " VALUES (?, ?, ?, ?)"
                    " ON CONFLICT(session_id, batch_idx) DO UPDATE"
                    " SET losses = excluded.losses,"
                    "     images = excluded.images,"
                    "     reported_at = datetime('now')",
                    (session_id, batch_idx, losses_json, images_json),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_batch_losses(
        self, session_id: str, batch_idx: int
    ) -> tuple[list[float], list[str]] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT losses, images FROM batch_losses"
                " WHERE session_id = ? AND batch_idx = ?",
                (session_id, batch_idx),
            ).fetchone()
            if row is None:
                return None
            return json.loads(row["losses"]), json.loads(row["images"])

    def confirmed_batch_losses(
        self, session_id: str
    ) -> list[tuple[int, list[float], list[str]]]:
        """Single-shot snapshot of every reported loss of confirmed batches.

        The join with ``confirmations`` means a row shows up only once its
        batch is confirmed, and the whole statement is executed under the
        store lock: entries can never be half-written because reports
        replace a row in one transaction. This is the one internal instant
        an add-on selection is allowed to observe.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT b.batch_idx, b.losses, b.images FROM batch_losses b"
                " JOIN confirmations c"
                "   ON c.session_id = b.session_id AND c.batch_idx = b.batch_idx"
                " WHERE b.session_id = ?"
                " ORDER BY b.batch_idx",
                (session_id,),
            ).fetchall()
        return [
            (row["batch_idx"], json.loads(row["losses"]), json.loads(row["images"]))
            for row in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
