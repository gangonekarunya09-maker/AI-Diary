"""SQLite persistence layer.

Plain sqlite3, no ORM.  The database is the single source of truth for
diary entries, structured memory, people, photos and conversations.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Iterator

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT NOT NULL,
    entry_date      TEXT NOT NULL,
    raw_transcript  TEXT NOT NULL,
    text            TEXT NOT NULL,
    title           TEXT,
    mood            TEXT,
    mood_confidence REAL,
    summary         TEXT,
    audio_path      TEXT,
    analysis_json   TEXT,
    analysis_source TEXT NOT NULL DEFAULT 'none'
);

CREATE TABLE IF NOT EXISTS emotions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id   INTEGER NOT NULL REFERENCES entries(id) ON DELETE CASCADE,
    label      TEXT NOT NULL,
    intensity  REAL,
    confidence REAL
);

CREATE TABLE IF NOT EXISTS people (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL UNIQUE COLLATE NOCASE,
    notes      TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS entry_people (
    entry_id  INTEGER NOT NULL REFERENCES entries(id) ON DELETE CASCADE,
    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    context   TEXT,
    PRIMARY KEY (entry_id, person_id)
);

CREATE TABLE IF NOT EXISTS memories (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    kind       TEXT NOT NULL CHECK (kind IN ('daily', 'longterm', 'episodic')),
    text       TEXT NOT NULL,
    entry_id   INTEGER REFERENCES entries(id) ON DELETE SET NULL,
    person_id  INTEGER REFERENCES people(id) ON DELETE SET NULL,
    confidence REAL NOT NULL DEFAULT 0.5,
    status     TEXT NOT NULL DEFAULT 'inferred' CHECK (status IN ('inferred', 'confirmed')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS followups (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id   INTEGER REFERENCES entries(id) ON DELETE CASCADE,
    text       TEXT NOT NULL,
    status     TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'done')),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS photos (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id   INTEGER REFERENCES entries(id) ON DELETE CASCADE,
    path       TEXT NOT NULL,
    caption    TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    title      TEXT
);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content         TEXT NOT NULL,
    citations       TEXT,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS embeddings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    object_type TEXT NOT NULL,
    object_id   INTEGER NOT NULL,
    model       TEXT NOT NULL,
    dim         INTEGER NOT NULL,
    vector      BLOB NOT NULL,
    updated_at  TEXT NOT NULL,
    UNIQUE (object_type, object_id)
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE INDEX IF NOT EXISTS idx_entries_date ON entries(entry_date);
CREATE INDEX IF NOT EXISTS idx_memories_kind ON memories(kind);
CREATE INDEX IF NOT EXISTS idx_memories_entry ON memories(entry_id);
CREATE INDEX IF NOT EXISTS idx_followups_status ON followups(status);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id);
"""

FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
    text, raw_transcript, content='entries', content_rowid='id'
);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    text, content='memories', content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS entries_ai AFTER INSERT ON entries BEGIN
    INSERT INTO entries_fts(rowid, text, raw_transcript) VALUES (new.id, new.text, new.raw_transcript);
END;
CREATE TRIGGER IF NOT EXISTS entries_ad AFTER DELETE ON entries BEGIN
    INSERT INTO entries_fts(entries_fts, rowid, text, raw_transcript)
    VALUES ('delete', old.id, old.text, old.raw_transcript);
END;
CREATE TRIGGER IF NOT EXISTS entries_au AFTER UPDATE ON entries BEGIN
    INSERT INTO entries_fts(entries_fts, rowid, text, raw_transcript)
    VALUES ('delete', old.id, old.text, old.raw_transcript);
    INSERT INTO entries_fts(rowid, text, raw_transcript) VALUES (new.id, new.text, new.raw_transcript);
END;
CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text);
END;
"""


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def today_str() -> str:
    return date.today().isoformat()


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self._lock = __import__("threading").RLock()
        self._fts = False
        self._closed = False
        self._create_schema()

    # ------------------------------------------------------------------
    def _create_schema(self) -> None:
        with self._lock:
            self.conn.executescript(SCHEMA)
            try:
                self.conn.executescript(FTS_SCHEMA)
                self._fts = True
            except sqlite3.OperationalError:
                self._fts = False
            self.conn.execute(
                "INSERT INTO meta(key, value) VALUES('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(SCHEMA_VERSION),),
            )
            self.conn.commit()

    @property
    def fts_enabled(self) -> bool:
        return self._fts

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self.conn
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise

    def close(self) -> None:
        """Close once; restore and shutdown may both ask for it."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self.conn.close()

    def checkpoint(self) -> None:
        """Flush the WAL so a file copy is a consistent snapshot."""
        with self._lock:
            if self._closed:
                return
            try:
                self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                self.conn.commit()
            except sqlite3.Error:
                pass

    # -- entries -------------------------------------------------------
    def add_entry(
        self,
        *,
        raw_transcript: str,
        text: str,
        title: str | None = None,
        mood: str | None = None,
        mood_confidence: float | None = None,
        summary: str | None = None,
        audio_path: str | None = None,
        analysis_json: str | None = None,
        entry_date: str | None = None,
        created_at: str | None = None,
        analysis_source: str = "none",
    ) -> int:
        with self.transaction() as conn:
            cur = conn.execute(
                """INSERT INTO entries
                   (created_at, entry_date, raw_transcript, text, title, mood,
                    mood_confidence, summary, audio_path, analysis_json, analysis_source)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    created_at or now_iso(),
                    entry_date or today_str(),
                    raw_transcript,
                    text,
                    title,
                    mood,
                    mood_confidence,
                    summary,
                    audio_path,
                    analysis_json,
                    analysis_source,
                ),
            )
            return int(cur.lastrowid)

    def update_entry(self, entry_id: int, **fields: Any) -> None:
        allowed = {
            "text", "title", "mood", "mood_confidence", "summary",
            "raw_transcript", "audio_path", "analysis_json", "analysis_source",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        assignments = ", ".join(f"{key}=?" for key in updates)
        with self.transaction() as conn:
            conn.execute(
                f"UPDATE entries SET {assignments} WHERE id=?",
                (*updates.values(), entry_id),
            )

    def get_entry(self, entry_id: int) -> dict | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM entries WHERE id=?", (entry_id,)
            ).fetchone()
        return dict(row) if row else None

    def delete_entry(self, entry_id: int) -> None:
        with self.transaction() as conn:
            conn.execute(
                "DELETE FROM embeddings WHERE object_type='entry' AND object_id=?",
                (entry_id,),
            )
            for mem in conn.execute(
                "SELECT id FROM memories WHERE entry_id=?", (entry_id,)
            ).fetchall():
                conn.execute(
                    "DELETE FROM embeddings WHERE object_type='memory' AND object_id=?",
                    (mem["id"],),
                )
            conn.execute("DELETE FROM memories WHERE entry_id=?", (entry_id,))
            conn.execute("DELETE FROM photos WHERE entry_id=?", (entry_id,))
            conn.execute("DELETE FROM emotions WHERE entry_id=?", (entry_id,))
            conn.execute("DELETE FROM entry_people WHERE entry_id=?", (entry_id,))
            conn.execute("DELETE FROM followups WHERE entry_id=?", (entry_id,))
            conn.execute("DELETE FROM entries WHERE id=?", (entry_id,))

    def list_entries(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict]:
        sql = "SELECT * FROM entries"
        clauses: list[str] = []
        params: list[Any] = []
        if date_from:
            clauses.append("entry_date >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("entry_date <= ?")
            params.append(date_to)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY entry_date DESC, id DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def recent_entries(self, limit: int = 3) -> list[dict]:
        return self.list_entries(limit=limit)

    def entries_on(self, day: str) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM entries WHERE entry_date=? ORDER BY id DESC", (day,)
            ).fetchall()
        return [dict(r) for r in rows]

    def dates_with_entries(self) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT entry_date, COUNT(*) AS count FROM entries "
                "GROUP BY entry_date ORDER BY entry_date DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def search_entries(self, query: str, limit: int = 50) -> list[dict]:
        query = query.strip()
        if not query:
            return []
        with self._lock:
            if self._fts:
                try:
                    rows = self.conn.execute(
                        "SELECT e.* FROM entries_fts f JOIN entries e ON e.id=f.rowid "
                        "WHERE entries_fts MATCH ? ORDER BY rank LIMIT ?",
                        (_fts_query(query), limit),
                    ).fetchall()
                    return [dict(r) for r in rows]
                except sqlite3.OperationalError:
                    pass
            rows = self.conn.execute(
                "SELECT * FROM entries WHERE text LIKE ? OR raw_transcript LIKE ? "
                "ORDER BY entry_date DESC LIMIT ?",
                (f"%{query}%", f"%{query}%", limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def mood_history(self, limit: int = 60) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT entry_date, mood, mood_confidence, title FROM entries "
                "WHERE mood IS NOT NULL ORDER BY entry_date DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    # -- emotions / people --------------------------------------------
    def add_emotion(
        self, entry_id: int, label: str, intensity: float | None, confidence: float | None
    ) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO emotions(entry_id, label, intensity, confidence) VALUES (?,?,?,?)",
                (entry_id, label, intensity, confidence),
            )

    def emotions_for(self, entry_id: int) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM emotions WHERE entry_id=?", (entry_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def upsert_person(self, name: str, notes: str | None = None) -> int:
        name = name.strip()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT id FROM people WHERE name=?", (name,)
            ).fetchone()
            if row:
                if notes:
                    conn.execute(
                        "UPDATE people SET notes=COALESCE(notes,'') || ? WHERE id=?",
                        (f"\n{notes}" if notes else "", row["id"]),
                    )
                return int(row["id"])
            cur = conn.execute(
                "INSERT INTO people(name, notes, created_at) VALUES (?,?,?)",
                (name, notes, now_iso()),
            )
            return int(cur.lastrowid)

    def link_person(self, entry_id: int, person_id: int, context: str | None) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO entry_people(entry_id, person_id, context) VALUES (?,?,?)",
                (entry_id, person_id, context),
            )

    def people_for(self, entry_id: int) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT p.*, ep.context FROM entry_people ep "
                "JOIN people p ON p.id=ep.person_id WHERE ep.entry_id=?",
                (entry_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_people(self) -> list[dict]:
        with self._lock:
            rows = self.conn.execute("SELECT * FROM people ORDER BY name").fetchall()
        return [dict(r) for r in rows]

    def people_with_counts(self) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT p.*, COUNT(ep.entry_id) AS entry_count FROM people p "
                "LEFT JOIN entry_people ep ON ep.person_id=p.id "
                "GROUP BY p.id ORDER BY p.name"
            ).fetchall()
        return [dict(r) for r in rows]

    def memories_for(self, entry_id: int) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM memories WHERE entry_id=? ORDER BY id", (entry_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def person_contexts(self, person_id: int) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT ep.context, e.entry_date, e.id AS entry_id FROM entry_people ep "
                "JOIN entries e ON e.id=ep.entry_id WHERE ep.person_id=? "
                "ORDER BY e.entry_date DESC",
                (person_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # -- memories ------------------------------------------------------
    def add_memory(
        self,
        *,
        kind: str,
        text: str,
        entry_id: int | None = None,
        person_id: int | None = None,
        confidence: float = 0.5,
        status: str = "inferred",
    ) -> int:
        if kind not in {"daily", "longterm", "episodic"}:
            kind = "daily"
        if status not in {"inferred", "confirmed"}:
            status = "inferred"
        stamp = now_iso()
        with self.transaction() as conn:
            cur = conn.execute(
                """INSERT INTO memories
                   (kind, text, entry_id, person_id, confidence, status, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (kind, text, entry_id, person_id, confidence, status, stamp, stamp),
            )
            return int(cur.lastrowid)

    def get_memory(self, memory_id: int) -> dict | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM memories WHERE id=?", (memory_id,)
            ).fetchone()
        return dict(row) if row else None

    def update_memory(self, memory_id: int, **fields: Any) -> None:
        allowed = {"text", "kind", "confidence", "status", "person_id"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        updates["updated_at"] = now_iso()
        assignments = ", ".join(f"{key}=?" for key in updates)
        with self.transaction() as conn:
            conn.execute(
                f"UPDATE memories SET {assignments} WHERE id=?",
                (*updates.values(), memory_id),
            )

    def delete_memory(self, memory_id: int) -> None:
        with self.transaction() as conn:
            conn.execute(
                "DELETE FROM embeddings WHERE object_type='memory' AND object_id=?",
                (memory_id,),
            )
            conn.execute("DELETE FROM memories WHERE id=?", (memory_id,))

    def list_memories(
        self, *, kind: str | None = None, limit: int = 200
    ) -> list[dict]:
        sql = "SELECT * FROM memories"
        params: list[Any] = []
        if kind:
            sql += " WHERE kind=?"
            params.append(kind)
        sql += " ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def search_memories(self, query: str, limit: int = 50) -> list[dict]:
        query = query.strip()
        if not query:
            return self.list_memories(limit=limit)
        with self._lock:
            if self._fts:
                try:
                    rows = self.conn.execute(
                        "SELECT m.* FROM memories_fts f JOIN memories m ON m.id=f.rowid "
                        "WHERE memories_fts MATCH ? ORDER BY rank LIMIT ?",
                        (_fts_query(query), limit),
                    ).fetchall()
                    return [dict(r) for r in rows]
                except sqlite3.OperationalError:
                    pass
            rows = self.conn.execute(
                "SELECT * FROM memories WHERE text LIKE ? ORDER BY updated_at DESC LIMIT ?",
                (f"%{query}%", limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def all_memories_for_index(self) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM memories ORDER BY updated_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    # -- follow-ups ----------------------------------------------------
    def add_followup(self, entry_id: int | None, text: str) -> int:
        with self.transaction() as conn:
            cur = conn.execute(
                "INSERT INTO followups(entry_id, text, status, created_at) VALUES (?,?, 'open', ?)",
                (entry_id, text, now_iso()),
            )
            return int(cur.lastrowid)

    def open_followups(self, limit: int = 10) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM followups WHERE status='open' ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def set_followup_status(self, followup_id: int, status: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                "UPDATE followups SET status=? WHERE id=?", (status, followup_id)
            )

    # -- photos --------------------------------------------------------
    def add_photo(self, entry_id: int | None, path: str, caption: str | None = None) -> int:
        with self.transaction() as conn:
            cur = conn.execute(
                "INSERT INTO photos(entry_id, path, caption, created_at) VALUES (?,?,?,?)",
                (entry_id, path, caption, now_iso()),
            )
            return int(cur.lastrowid)

    def photos_for(self, entry_id: int) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM photos WHERE entry_id=? ORDER BY id", (entry_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_photo(self, photo_id: int) -> None:
        with self.transaction() as conn:
            conn.execute("DELETE FROM photos WHERE id=?", (photo_id,))

    # -- conversations -------------------------------------------------
    def create_conversation(self, title: str | None = None) -> int:
        with self.transaction() as conn:
            cur = conn.execute(
                "INSERT INTO conversations(started_at, title) VALUES (?,?)",
                (now_iso(), title),
            )
            return int(cur.lastrowid)

    def latest_conversation(self) -> dict | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM conversations ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return dict(row) if row else None

    def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        citations: list[dict] | None = None,
    ) -> int:
        with self.transaction() as conn:
            cur = conn.execute(
                "INSERT INTO messages(conversation_id, role, content, citations, created_at) "
                "VALUES (?,?,?,?,?)",
                (
                    conversation_id,
                    role,
                    content,
                    json.dumps(citations or [], ensure_ascii=False),
                    now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def messages(self, conversation_id: int, limit: int = 200) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM (SELECT * FROM messages WHERE conversation_id=? "
                "ORDER BY id DESC LIMIT ?) ORDER BY id",
                (conversation_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    # -- embeddings ----------------------------------------------------
    def upsert_embedding(
        self, object_type: str, object_id: int, model: str, vector: bytes, dim: int
    ) -> None:
        with self.transaction() as conn:
            conn.execute(
                """INSERT INTO embeddings(object_type, object_id, model, dim, vector, updated_at)
                   VALUES (?,?,?,?,?,?)
                   ON CONFLICT(object_type, object_id) DO UPDATE SET
                     model=excluded.model, dim=excluded.dim,
                     vector=excluded.vector, updated_at=excluded.updated_at""",
                (object_type, object_id, model, dim, vector, now_iso()),
            )

    def iter_embeddings(self, object_types: Iterable[str]) -> list[dict]:
        types = list(object_types)
        if not types:
            return []
        placeholders = ",".join("?" for _ in types)
        with self._lock:
            rows = self.conn.execute(
                f"SELECT * FROM embeddings WHERE object_type IN ({placeholders})",
                types,
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_embedding(self, object_type: str, object_id: int) -> None:
        with self.transaction() as conn:
            conn.execute(
                "DELETE FROM embeddings WHERE object_type=? AND object_id=?",
                (object_type, object_id),
            )

    # -- meta / stats --------------------------------------------------
    def get_meta(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT value FROM meta WHERE key=?", (key,)
            ).fetchone()
        return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO meta(key, value) VALUES (?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )

    def stats(self) -> dict:
        with self._lock:
            if self._closed:
                return {"entries": 0, "memories": 0, "people": 0, "photos": 0}
            entries = self.conn.execute("SELECT COUNT(*) c FROM entries").fetchone()["c"]
            memories = self.conn.execute("SELECT COUNT(*) c FROM memories").fetchone()["c"]
            people = self.conn.execute("SELECT COUNT(*) c FROM people").fetchone()["c"]
            photos = self.conn.execute("SELECT COUNT(*) c FROM photos").fetchone()["c"]
        return {
            "entries": entries,
            "memories": memories,
            "people": people,
            "photos": photos,
        }


def _fts_query(query: str) -> str:
    """Turn free text into a safe FTS5 OR query."""
    tokens = [t for t in query.replace('"', " ").split() if t.strip()]
    if not tokens:
        return '""'
    return " OR ".join(f'"{t}"' for t in tokens)
