"""SQLite persistence for local sessions, review decisions, memories and query audits."""

import hashlib
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter, time
from uuid import uuid4

from ..data import readonly
from ..glossary import normalize
from .core import ROOT
from .session import conditions_fingerprint

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    trace_id TEXT NOT NULL UNIQUE,
    db_id TEXT NOT NULL,
    question TEXT NOT NULL,
    metric_context TEXT NOT NULL,
    conditions TEXT NOT NULL,
    summary TEXT NOT NULL,
    decision TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS turns_session ON turns(session_id, id);
CREATE TABLE IF NOT EXISTS pending_confirmations (
    turn_id INTEGER PRIMARY KEY REFERENCES turns(id),
    trace_id TEXT NOT NULL UNIQUE,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS reviews (
    id TEXT PRIMARY KEY,
    turn_id INTEGER NOT NULL REFERENCES turns(id),
    status TEXT NOT NULL CHECK (status IN ('pending', 'approved', 'rejected')),
    sql TEXT NOT NULL,
    glossary_version TEXT NOT NULL,
    schema_fingerprint TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memories (
    review_id TEXT PRIMARY KEY REFERENCES reviews(id),
    db_id TEXT NOT NULL,
    question TEXT NOT NULL,
    sql TEXT NOT NULL,
    glossary_version TEXT NOT NULL,
    schema_fingerprint TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS memories_scope ON memories(db_id, glossary_version, schema_fingerprint);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY,
    trace_id TEXT NOT NULL UNIQUE,
    session_id TEXT,
    db_id TEXT,
    elapsed_s REAL NOT NULL,
    samples INTEGER NOT NULL,
    decision TEXT,
    error TEXT,
    early_stop_saved INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""
STORE_INIT = Lock()
CONFIRMATION_LEASE_SECONDS = 120


class ReviewConflict(ValueError):
    pass


class ConfirmationConflict(ValueError):
    pass


@dataclass
class Audit:
    session_id: str | None = None
    db_id: str | None = None
    trace_id: str = field(default_factory=lambda: uuid4().hex)
    started: float = field(default_factory=perf_counter)
    samples: int = 0
    decision: str | None = None
    error: str | None = None
    early_stop_saved: int = 0


def schema_fingerprint(path):
    with readonly(path) as conn:
        statements = [row[0] for row in conn.execute(
            "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type, name"
        )]
    return hashlib.sha256(json.dumps(statements, ensure_ascii=False).encode()).hexdigest()


class Store:
    def __init__(self, path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)
            # Older reservations have no lease and are available for immediate takeover.
            conn.execute("BEGIN IMMEDIATE")
            if "expires_at" not in {column["name"] for column in conn.execute("PRAGMA table_info(pending_confirmations)")}:
                conn.execute("ALTER TABLE pending_confirmations ADD COLUMN expires_at REAL NOT NULL DEFAULT 0")

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            yield conn

    def new_session(self):
        session_id = uuid4().hex
        with self.connection() as conn:
            conn.execute("INSERT INTO sessions(id) VALUES (?)", (session_id,))
        return session_id

    def history(self, session_id):
        with self.connection() as conn:
            if conn.execute("SELECT 1 FROM sessions WHERE id=?", (session_id,)).fetchone() is None:
                raise KeyError(session_id)
            rows = conn.execute("SELECT * FROM turns WHERE session_id=? ORDER BY id DESC LIMIT 3", (session_id,))
            return [dict(row) | {"metric_context": json.loads(row["metric_context"])} for row in rows]

    def claim_confirmation(self, session_id, turn_id, trace_id):
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = time()
            claimed = conn.execute(
                """INSERT INTO pending_confirmations(turn_id, trace_id, expires_at)
                   SELECT id, ?, ? FROM turns WHERE id=? AND id=(
                       SELECT id FROM turns WHERE session_id=? ORDER BY id DESC LIMIT 1
                   ) ON CONFLICT(turn_id) DO UPDATE SET trace_id=excluded.trace_id, expires_at=excluded.expires_at
                     WHERE pending_confirmations.expires_at <= ?""",
                (trace_id, now + CONFIRMATION_LEASE_SECONDS, turn_id, session_id, now),
            )
            if claimed.rowcount != 1:
                raise ConfirmationConflict(turn_id)

    def release_confirmation(self, trace_id):
        with self.connection() as conn:
            conn.execute("DELETE FROM pending_confirmations WHERE trace_id=?", (trace_id,))

    def finish_turn(self, audit, question, context, conditions, outcome, fingerprint, *, confirmation_turn_id=None):
        summary = {key: outcome[key] for key in ("sql", "row_count", "consistency", "reasons") if key in outcome}
        with self.connection() as conn:
            if confirmation_turn_id is not None:
                conn.execute("BEGIN IMMEDIATE")
                claimed = conn.execute(
                    """DELETE FROM pending_confirmations WHERE turn_id=? AND trace_id=? AND turn_id=(
                           SELECT id FROM turns WHERE session_id=? ORDER BY id DESC LIMIT 1
                       )""",
                    (confirmation_turn_id, audit.trace_id, audit.session_id),
                )
                if claimed.rowcount != 1:
                    raise ConfirmationConflict(confirmation_turn_id)
            turn = conn.execute(
                """INSERT INTO turns(session_id, trace_id, db_id, question, metric_context, conditions, summary, decision)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (audit.session_id, audit.trace_id, audit.db_id, question, json.dumps(context, ensure_ascii=False),
                 conditions, json.dumps(summary, ensure_ascii=False), audit.decision),
            )
            review_id = None
            if audit.decision == "needs_review" and outcome.get("sql"):
                review_id = uuid4().hex
                conn.execute(
                    """INSERT INTO reviews(id, turn_id, status, sql, glossary_version, schema_fingerprint)
                       VALUES (?, ?, 'pending', ?, ?, ?)""",
                    (review_id, turn.lastrowid, outcome["sql"], (context or {}).get("version", ""), fingerprint),
                )
            self._write_audit(conn, audit)
        return review_id

    def change_review(self, review_id, status):
        with self.connection() as conn:
            updated = conn.execute("UPDATE reviews SET status=? WHERE id=? AND status='pending'", (status, review_id))
            if not updated.rowcount:
                if conn.execute("SELECT 1 FROM reviews WHERE id=?", (review_id,)).fetchone() is None:
                    raise KeyError(review_id)
                raise ReviewConflict(review_id)
            if status == "approved":
                approved = conn.execute(
                    """SELECT t.db_id, t.question, t.metric_context, t.conditions,
                              r.sql, r.glossary_version, r.schema_fingerprint
                       FROM reviews r JOIN turns t ON t.id=r.turn_id WHERE r.id=?""",
                    (review_id,),
                ).fetchone()
                scope = (approved["db_id"], approved["glossary_version"], approved["schema_fingerprint"])
                key = self._memory_key(approved)
                duplicates = [(row["review_id"],) for row in self._memory_rows(conn, *scope)
                              if self._memory_key(row) == key]
                conn.executemany("DELETE FROM memories WHERE review_id=?", duplicates)
                conn.execute(
                    """INSERT INTO memories(review_id, db_id, question, sql, glossary_version, schema_fingerprint)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (review_id, approved["db_id"], approved["question"], approved["sql"], *scope[1:]),
                )

    @staticmethod
    def _memory_key(row):
        context = json.loads(row["metric_context"]) or {}
        metric_ids = frozenset(metric["id"] for metric in context.get("matched", []))
        condition_key = conditions_fingerprint(row["conditions"], context.get("rules", []))
        return normalize(row["question"]), metric_ids, condition_key

    @staticmethod
    def _memory_rows(conn, db_id, version, fingerprint):
        return conn.execute(
            """SELECT m.*, t.metric_context, t.conditions FROM memories m
               JOIN reviews r ON r.id=m.review_id JOIN turns t ON t.id=r.turn_id
               WHERE m.db_id=? AND m.glossary_version=? AND m.schema_fingerprint=?
               ORDER BY m.rowid DESC""",
            (db_id, version, fingerprint),
        )

    def memories(self, db_id, version, fingerprint):
        with self.connection() as conn:
            memories = []
            seen = set()
            for row in self._memory_rows(conn, db_id, version, fingerprint):
                key = self._memory_key(row)
                if key not in seen:
                    seen.add(key)
                    memory = dict(row)
                    del memory["metric_context"]
                    del memory["conditions"]
                    _, metric_ids, condition_key = key
                    memory["metric_ids"] = metric_ids
                    memory["conditions_fingerprint"] = condition_key
                    memories.append(memory)
            return memories

    @staticmethod
    def _write_audit(conn, audit):
        conn.execute(
            """INSERT INTO audit(trace_id, session_id, db_id, elapsed_s, samples, decision, error, early_stop_saved)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (audit.trace_id, audit.session_id, audit.db_id, perf_counter() - audit.started,
             audit.samples, audit.decision, audit.error, audit.early_stop_saved),
        )

    def write_audit(self, audit):
        with self.connection() as conn:
            self._write_audit(conn, audit)

    def audit(self, limit):
        with self.connection() as conn:
            return [dict(row) for row in conn.execute("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,))]

    def metrics(self):
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT decision, count(*) AS requests, sum(elapsed_s) AS elapsed_s,
                          sum(samples) AS samples, sum(early_stop_saved) AS early_stop_saved
                   FROM audit GROUP BY decision ORDER BY decision"""
            ).fetchall()
        requests = sum(row["requests"] for row in rows)
        return {
            "requests": requests,
            "avg_elapsed_s": sum(row["elapsed_s"] for row in rows) / requests if requests else None,
            "avg_samples": sum(row["samples"] for row in rows) / requests if requests else None,
            "early_stop_saved": sum(row["early_stop_saved"] for row in rows),
            "decision_shares": {row["decision"] or "no_decision": row["requests"] / requests for row in rows},
        }


@lru_cache(maxsize=8)
def _store(path):
    return Store(path)


def state_store():
    path = Path(os.environ.get("VSA_STATE_DB") or ROOT / "data/state.sqlite").resolve()
    with STORE_INIT:
        return _store(path)
