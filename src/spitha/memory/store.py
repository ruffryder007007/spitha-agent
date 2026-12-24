"""KV-cache-safe persistent cross-session memory store backed by SQLite + FTS5."""

from __future__ import annotations

import difflib
import json
import math
import re
import sqlite3
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_NON_ALNUM_RE = re.compile(r"[^\w\s]+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")

_NEAR_DUP_RATIO = 0.92
_NEAR_DUP_JACCARD = 0.85
_NEAR_DUP_MIN_CHARS = 12
_RECENCY_DECAY_DAYS = 30.0


@dataclass(slots=True)
class MemoryItem:
    """A single persisted long-term memory record."""

    id: int
    key: str | None
    content: str
    category: str = "fact"
    tags: list[str] = field(default_factory=list)
    importance: float = 0.7
    created_at: float = 0.0
    updated_at: float = 0.0
    access_count: int = 0
    pinned: bool = False
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "key": self.key,
            "content": self.content,
            "category": self.category,
            "tags": list(self.tags),
            "importance": self.importance,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "access_count": self.access_count,
            "pinned": self.pinned,
            "score": round(self.score, 4),
        }


def _normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for deduplication."""
    cleaned = _NON_ALNUM_RE.sub(" ", text.lower())
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _normalize_tags(tags: Sequence[str] | None) -> list[str]:
    if not tags:
        return []
    seen: set[str] = set()
    result: list[str] = []
    for raw in tags:
        tag = str(raw).strip().lower()
        if tag and tag not in seen:
            seen.add(tag)
            result.append(tag)
    return result


def _merge_tags(existing: Sequence[str], incoming: Sequence[str]) -> list[str]:
    return _normalize_tags([*existing, *incoming])


def _tokenize(text: str) -> list[str]:
    seen: set[str] = set()
    tokens: list[str] = []
    for match in _TOKEN_RE.findall(text.lower()):
        if match not in seen:
            seen.add(match)
            tokens.append(match)
    return tokens


def _build_fts_query(query: str) -> str:
    tokens = _tokenize(query)
    if not tokens:
        return ""
    # Prefix matching lets partial terms match cleanly; OR + BM25 naturally ranks
    # documents matching more query terms higher.
    escaped = [f'"{tok.replace(chr(34), "")}"*' for tok in tokens[:16]]
    return " OR ".join(escaped)


def _truncate_inline(text: str, max_len: int) -> str:
    single = _WHITESPACE_RE.sub(" ", text).strip()
    if max_len <= 0:
        return ""
    if len(single) <= max_len:
        return single
    if max_len <= 3:
        return single[:max_len]
    return single[: max_len - 3].rstrip() + "..."


class MemoryStore:
    """Fast local SQLite + FTS5 persistent memory store with zero ML dependencies.

    Designed for KV-cache safety:
    - `build_epoch_preamble()` produces a deterministic, strictly bounded block
      intended to be injected ONLY at session start and after epoch compaction.
    - Mid-epoch recall happens via explicit `memory_search` tool calls appended
      to conversation history without mutating the static prompt prefix.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        enable_fts: bool | None = None,
    ) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = ":memory:" if self._is_memory else str(Path(db_path).expanduser())
        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._closed = False
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._fts_enabled = False
        self._init_db(enable_fts=enable_fts)

    @property
    def fts_enabled(self) -> bool:
        return self._fts_enabled

    def _init_db(self, *, enable_fts: bool | None) -> None:
        with self._lock:
            cur = self._conn.cursor()
            if not self._is_memory:
                cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA busy_timeout=5000")
            cur.execute("PRAGMA temp_store=MEMORY")

            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT UNIQUE,
                    content TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'fact',
                    tags TEXT NOT NULL DEFAULT '[]',
                    importance REAL NOT NULL DEFAULT 0.7,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    pinned INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_memories_category
                    ON memories(category);
                CREATE INDEX IF NOT EXISTS idx_memories_pinned_imp
                    ON memories(pinned DESC, importance DESC, id ASC);
                CREATE INDEX IF NOT EXISTS idx_memories_updated
                    ON memories(updated_at DESC, id DESC);

                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    turn_count INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    epoch INTEGER NOT NULL,
                    summary TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_episodes_created
                    ON episodes(created_at DESC, id DESC);
                CREATE INDEX IF NOT EXISTS idx_episodes_session
                    ON episodes(session_id, epoch);
                """
            )

            if enable_fts is not False:
                try:
                    fts_existed = (
                        cur.execute(
                            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories_fts'"
                        ).fetchone()
                        is not None
                    )
                    cur.executescript(
                        """
                        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                            content,
                            key,
                            category,
                            tags,
                            content='memories',
                            content_rowid='id',
                            tokenize='unicode61 remove_diacritics 2'
                        );

                        CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                            INSERT INTO memories_fts(rowid, content, key, category, tags)
                            VALUES (new.id, new.content, COALESCE(new.key, ''), new.category, new.tags);
                        END;

                        CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                            INSERT INTO memories_fts(memories_fts, rowid, content, key, category, tags)
                            VALUES ('delete', old.id, old.content, COALESCE(old.key, ''), old.category, old.tags);
                        END;

                        CREATE TRIGGER IF NOT EXISTS memories_au
                        AFTER UPDATE OF content, key, category, tags ON memories BEGIN
                            INSERT INTO memories_fts(memories_fts, rowid, content, key, category, tags)
                            VALUES ('delete', old.id, old.content, COALESCE(old.key, ''), old.category, old.tags);
                            INSERT INTO memories_fts(rowid, content, key, category, tags)
                            VALUES (new.id, new.content, COALESCE(new.key, ''), new.category, new.tags);
                        END;
                        """
                    )
                    if not fts_existed:
                        has_rows = cur.execute("SELECT 1 FROM memories LIMIT 1").fetchone()
                        if has_rows is not None:
                            cur.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")
                    self._fts_enabled = True
                except sqlite3.OperationalError:
                    self._fts_enabled = False
                    if enable_fts is True:
                        raise

            self._conn.commit()

    def _row_to_item(self, row: sqlite3.Row, *, score: float = 0.0) -> MemoryItem:
        raw_tags = row["tags"]
        try:
            parsed_tags = json.loads(raw_tags) if raw_tags else []
            if not isinstance(parsed_tags, list):
                parsed_tags = []
        except (TypeError, json.JSONDecodeError):
            parsed_tags = []
        return MemoryItem(
            id=int(row["id"]),
            key=row["key"],
            content=str(row["content"]),
            category=str(row["category"]),
            tags=[str(t) for t in parsed_tags],
            importance=float(row["importance"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            access_count=int(row["access_count"]),
            pinned=bool(row["pinned"]),
            score=score,
        )

    def _find_near_duplicate(
        self,
        content: str,
        category: str,
    ) -> sqlite3.Row | None:
        norm_new = _normalize_text(content)
        if not norm_new:
            return None

        cur = self._conn.cursor()
        candidates: list[sqlite3.Row] = []

        # Narrow candidate set using FTS5 on larger tables, or scan directly when small.
        count_row = cur.execute(
            "SELECT COUNT(*) AS cnt FROM memories WHERE category = ?",
            (category,),
        ).fetchone()
        cat_count = int(count_row["cnt"]) if count_row else 0

        if cat_count <= 250 or not self._fts_enabled:
            candidates = cur.execute(
                "SELECT * FROM memories WHERE category = ? ORDER BY updated_at DESC LIMIT 250",
                (category,),
            ).fetchall()
        else:
            fts_q = _build_fts_query(content)
            if fts_q:
                try:
                    candidates = cur.execute(
                        """
                        SELECT m.*
                        FROM memories_fts f
                        JOIN memories m ON m.id = f.rowid
                        WHERE memories_fts MATCH ? AND m.category = ?
                        ORDER BY bm25(memories_fts)
                        LIMIT 25
                        """,
                        (fts_q, category),
                    ).fetchall()
                except sqlite3.OperationalError:
                    candidates = []
            if not candidates:
                candidates = cur.execute(
                    "SELECT * FROM memories WHERE category = ? ORDER BY updated_at DESC LIMIT 50",
                    (category,),
                ).fetchall()

        best_row: sqlite3.Row | None = None
        best_ratio = 0.0
        for row in candidates:
            norm_existing = _normalize_text(str(row["content"]))
            if norm_existing == norm_new:
                return row
            if len(norm_new) >= _NEAR_DUP_MIN_CHARS and len(norm_existing) >= _NEAR_DUP_MIN_CHARS:
                # Fast length-ratio prefilter before SequenceMatcher
                shorter, longer = (
                    (len(norm_new), len(norm_existing))
                    if len(norm_new) <= len(norm_existing)
                    else (len(norm_existing), len(norm_new))
                )
                # Exact upper bound on SequenceMatcher.ratio() is 2 * shorter / (shorter + longer)
                if (2.0 * shorter) / (shorter + longer) < _NEAR_DUP_RATIO:
                    continue
                ratio = difflib.SequenceMatcher(None, norm_new, norm_existing).ratio()
                if ratio >= _NEAR_DUP_RATIO and ratio > best_ratio:
                    tokens_new = set(_tokenize(norm_new))
                    tokens_existing = set(_tokenize(norm_existing))
                    union = tokens_new | tokens_existing
                    jaccard = (len(tokens_new & tokens_existing) / len(union)) if union else 0.0
                    if jaccard >= _NEAR_DUP_JACCARD:
                        best_ratio = ratio
                        best_row = row

        return best_row

    def save(
        self,
        content: str,
        category: str = "fact",
        tags: Sequence[str] | None = None,
        importance: float = 0.7,
        key: str | None = None,
        pinned: bool = False,
    ) -> MemoryItem:
        """Save a memory, upserting by `key` or deduplicating near-identical content."""
        cleaned_content = content.strip()
        if not cleaned_content:
            raise ValueError("Memory content must not be empty.")

        norm_category = (category or "fact").strip().lower() or "fact"
        norm_tags = _normalize_tags(tags)
        clamped_importance = max(0.0, min(1.0, float(importance)))
        norm_key = key.strip() if isinstance(key, str) and key.strip() else None
        pin_int = 1 if pinned else 0
        now = time.time()

        with self._lock:
            cur = self._conn.cursor()

            if norm_key is not None:
                existing = cur.execute(
                    "SELECT * FROM memories WHERE key = ?",
                    (norm_key,),
                ).fetchone()
                if existing is not None:
                    existing_tags = self._row_to_item(existing).tags
                    merged_tags = norm_tags if norm_tags else existing_tags
                    cur.execute(
                        """
                        UPDATE memories
                        SET content = ?, category = ?, tags = ?, importance = ?,
                            updated_at = ?, pinned = ?
                        WHERE id = ?
                        """,
                        (
                            cleaned_content,
                            norm_category,
                            json.dumps(merged_tags),
                            clamped_importance,
                            now,
                            pin_int,
                            int(existing["id"]),
                        ),
                    )
                    self._conn.commit()
                    updated = cur.execute(
                        "SELECT * FROM memories WHERE id = ?",
                        (int(existing["id"]),),
                    ).fetchone()
                    assert updated is not None
                    return self._row_to_item(updated)
            else:
                dup = self._find_near_duplicate(cleaned_content, norm_category)
                if dup is not None:
                    dup_item = self._row_to_item(dup)
                    merged_tags = _merge_tags(dup_item.tags, norm_tags)
                    merged_importance = max(dup_item.importance, clamped_importance)
                    merged_pinned = 1 if (dup_item.pinned or pinned) else 0
                    cur.execute(
                        """
                        UPDATE memories
                        SET content = ?, tags = ?, importance = ?, updated_at = ?, pinned = ?
                        WHERE id = ?
                        """,
                        (
                            cleaned_content,
                            json.dumps(merged_tags),
                            merged_importance,
                            now,
                            merged_pinned,
                            dup_item.id,
                        ),
                    )
                    self._conn.commit()
                    updated = cur.execute(
                        "SELECT * FROM memories WHERE id = ?",
                        (dup_item.id,),
                    ).fetchone()
                    assert updated is not None
                    return self._row_to_item(updated)

            cur.execute(
                """
                INSERT INTO memories (
                    key, content, category, tags, importance,
                    created_at, updated_at, access_count, pinned
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    norm_key,
                    cleaned_content,
                    norm_category,
                    json.dumps(norm_tags),
                    clamped_importance,
                    now,
                    now,
                    pin_int,
                ),
            )
            memory_id = int(cur.lastrowid)
            self._conn.commit()
            row = cur.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
            assert row is not None
            return self._row_to_item(row)

    def get(self, memory_id: int) -> MemoryItem | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE id = ?",
                (int(memory_id),),
            ).fetchone()
            return self._row_to_item(row) if row is not None else None

    def get_by_key(self, key: str) -> MemoryItem | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE key = ?",
                (key.strip(),),
            ).fetchone()
            return self._row_to_item(row) if row is not None else None

    def _query_candidates_fts(
        self,
        query: str,
        limit: int,
        category: str | None,
    ) -> list[tuple[sqlite3.Row, float]]:
        fts_q = _build_fts_query(query)
        if not fts_q:
            return []

        pool_limit = max(limit * 4, 24)
        cur = self._conn.cursor()
        try:
            if category:
                rows = cur.execute(
                    """
                    SELECT m.*, bm25(memories_fts, 1.0, 2.0, 0.8, 1.5) AS rank
                    FROM memories_fts
                    JOIN memories m ON m.id = memories_fts.rowid
                    WHERE memories_fts MATCH ? AND m.category = ?
                    ORDER BY rank ASC, m.id ASC
                    LIMIT ?
                    """,
                    (fts_q, category, pool_limit),
                ).fetchall()
            else:
                rows = cur.execute(
                    """
                    SELECT m.*, bm25(memories_fts, 1.0, 2.0, 0.8, 1.5) AS rank
                    FROM memories_fts
                    JOIN memories m ON m.id = memories_fts.rowid
                    WHERE memories_fts MATCH ?
                    ORDER BY rank ASC, m.id ASC
                    LIMIT ?
                    """,
                    (fts_q, pool_limit),
                ).fetchall()
        except sqlite3.OperationalError:
            return []

        norm_query = query.strip().lower()
        results: list[tuple[sqlite3.Row, float]] = []
        for row in rows:
            raw_bm25 = abs(float(row["rank"]))
            # Smoothly map unbounded positive BM25 magnitude into [0, 1)
            text_score = raw_bm25 / (raw_bm25 + 1.0)
            haystack = f"{row['key'] or ''} {row['content']}".lower()
            if norm_query and norm_query in haystack:
                text_score = min(1.0, text_score + 0.15)
            results.append((row, text_score))
        return results

    def _query_candidates_fallback(
        self,
        query: str,
        limit: int,
        category: str | None,
    ) -> list[tuple[sqlite3.Row, float]]:
        tokens = _tokenize(query)
        raw_query = query.strip().lower()
        terms = tokens if tokens else ([raw_query] if raw_query else [])
        if not terms:
            return []

        like_clauses: list[str] = []
        params: list[Any] = []
        for term in terms[:12]:
            pattern = f"%{term}%"
            like_clauses.append(
                "(LOWER(content) LIKE ? OR LOWER(COALESCE(key, '')) LIKE ? "
                "OR LOWER(category) LIKE ? OR LOWER(tags) LIKE ?)"
            )
            params.extend([pattern, pattern, pattern, pattern])

        where_sql = "(" + " OR ".join(like_clauses) + ")"
        if category:
            where_sql = f"category = ? AND {where_sql}"
            params.insert(0, category)

        pool_limit = max(limit * 6, 40)
        params.append(pool_limit)
        rows = self._conn.execute(
            f"SELECT * FROM memories WHERE {where_sql} ORDER BY updated_at DESC, id ASC LIMIT ?",
            params,
        ).fetchall()

        results: list[tuple[sqlite3.Row, float]] = []
        for row in rows:
            content_l = str(row["content"]).lower()
            key_l = str(row["key"] or "").lower()
            tags_l = str(row["tags"]).lower()
            cat_l = str(row["category"]).lower()
            combined = f"{key_l} {content_l} {tags_l} {cat_l}"

            matched = 0.0
            for term in terms:
                if term in key_l:
                    matched += 1.25
                elif term in tags_l:
                    matched += 1.1
                elif term in content_l or term in cat_l:
                    matched += 1.0
            if matched <= 0.0:
                continue

            coverage = min(1.0, matched / len(terms))
            phrase_bonus = 0.15 if (raw_query and raw_query in combined) else 0.0
            text_score = min(1.0, 0.85 * coverage + phrase_bonus)
            results.append((row, text_score))
        return results

    def search(
        self,
        query: str,
        limit: int = 6,
        category: str | None = None,
    ) -> list[MemoryItem]:
        """Hybrid search combining FTS5 BM25 (or LIKE fallback) + importance + recency decay."""
        if limit <= 0:
            return []

        norm_category = category.strip().lower() if isinstance(category, str) and category.strip() else None
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return self.list_recent(limit=limit, category=norm_category)

        now = time.time()
        with self._lock:
            candidates: list[tuple[sqlite3.Row, float]] = []
            if self._fts_enabled:
                candidates = self._query_candidates_fts(cleaned_query, limit, norm_category)
            if not candidates:
                candidates = self._query_candidates_fallback(cleaned_query, limit, norm_category)

            if not candidates:
                return []

            scored: list[MemoryItem] = []
            for row, text_score in candidates:
                importance = float(row["importance"])
                updated_at = float(row["updated_at"])
                pinned = bool(row["pinned"])
                age_days = max(0.0, (now - updated_at) / 86400.0)
                recency_score = math.exp(-age_days / _RECENCY_DECAY_DAYS)
                pinned_bonus = 0.12 if pinned else 0.0

                hybrid_score = (
                    0.55 * text_score
                    + 0.25 * importance
                    + 0.20 * recency_score
                    + pinned_bonus
                )
                scored.append(self._row_to_item(row, score=hybrid_score))

            scored.sort(key=lambda item: (-item.score, -item.updated_at, item.id))
            top_items = scored[:limit]

            if top_items:
                ids = [item.id for item in top_items]
                placeholders = ",".join("?" for _ in ids)
                self._conn.execute(
                    f"UPDATE memories SET access_count = access_count + 1 WHERE id IN ({placeholders})",
                    ids,
                )
                self._conn.commit()
                for item in top_items:
                    item.access_count += 1

            return top_items

    def list_recent(
        self,
        limit: int = 20,
        category: str | None = None,
    ) -> list[MemoryItem]:
        """List most recently updated memories."""
        if limit <= 0:
            return []
        norm_category = category.strip().lower() if isinstance(category, str) and category.strip() else None
        with self._lock:
            if norm_category:
                rows = self._conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE category = ?
                    ORDER BY updated_at DESC, id DESC
                    LIMIT ?
                    """,
                    (norm_category, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM memories
                    ORDER BY updated_at DESC, id DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
            return [self._row_to_item(row) for row in rows]

    def delete(self, memory_id: int) -> bool:
        """Delete a memory by ID. Returns True if a row was removed."""
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM memories WHERE id = ?",
                (int(memory_id),),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def upsert_session(
        self,
        session_id: str,
        summary: str = "",
        turn_count: int | None = None,
    ) -> dict[str, Any]:
        """Create or update a session record."""
        sid = session_id.strip()
        if not sid:
            raise ValueError("session_id must not be empty.")
        now = time.time()
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM sessions WHERE id = ?",
                (sid,),
            ).fetchone()
            if existing is None:
                turns = int(turn_count) if turn_count is not None else 0
                self._conn.execute(
                    """
                    INSERT INTO sessions (id, created_at, updated_at, summary, turn_count)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (sid, now, now, summary.strip(), turns),
                )
            else:
                turns = int(turn_count) if turn_count is not None else int(existing["turn_count"])
                new_summary = summary.strip() if summary.strip() else str(existing["summary"])
                self._conn.execute(
                    """
                    UPDATE sessions
                    SET updated_at = ?, summary = ?, turn_count = ?
                    WHERE id = ?
                    """,
                    (now, new_summary, turns, sid),
                )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
            assert row is not None
            return {
                "id": str(row["id"]),
                "created_at": float(row["created_at"]),
                "updated_at": float(row["updated_at"]),
                "summary": str(row["summary"]),
                "turn_count": int(row["turn_count"]),
            }

    def record_episode(
        self,
        session_id: str,
        epoch: int,
        summary: str,
    ) -> dict[str, Any]:
        """Record an epoch compaction / session episode summary."""
        sid = session_id.strip()
        if not sid:
            raise ValueError("session_id must not be empty.")
        cleaned_summary = summary.strip()
        if not cleaned_summary:
            raise ValueError("Episode summary must not be empty.")

        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO episodes (session_id, epoch, summary, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (sid, int(epoch), cleaned_summary, now),
            )
            episode_id = int(cur.lastrowid)

            existing_sess = cur.execute(
                "SELECT turn_count FROM sessions WHERE id = ?",
                (sid,),
            ).fetchone()
            if existing_sess is None:
                cur.execute(
                    """
                    INSERT INTO sessions (id, created_at, updated_at, summary, turn_count)
                    VALUES (?, ?, ?, ?, 0)
                    """,
                    (sid, now, now, cleaned_summary),
                )
            else:
                cur.execute(
                    """
                    UPDATE sessions
                    SET updated_at = ?, summary = ?
                    WHERE id = ?
                    """,
                    (now, cleaned_summary, sid),
                )
            self._conn.commit()
            return {
                "id": episode_id,
                "session_id": sid,
                "epoch": int(epoch),
                "summary": cleaned_summary,
                "created_at": now,
            }

    def recent_episodes(
        self,
        limit: int = 3,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return the most recent episode summaries, newest first."""
        if limit <= 0:
            return []
        with self._lock:
            if session_id:
                rows = self._conn.execute(
                    """
                    SELECT id, session_id, epoch, summary, created_at
                    FROM episodes
                    WHERE session_id = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (session_id.strip(), int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT id, session_id, epoch, summary, created_at
                    FROM episodes
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
            return [
                {
                    "id": int(row["id"]),
                    "session_id": str(row["session_id"]),
                    "epoch": int(row["epoch"]),
                    "summary": str(row["summary"]),
                    "created_at": float(row["created_at"]),
                }
                for row in rows
            ]

    def stats(self) -> dict[str, Any]:
        """Return store counts, category distribution, and storage metadata."""
        with self._lock:
            total_memories = int(
                self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            )
            pinned_memories = int(
                self._conn.execute("SELECT COUNT(*) FROM memories WHERE pinned = 1").fetchone()[0]
            )
            cat_rows = self._conn.execute(
                "SELECT category, COUNT(*) AS cnt FROM memories GROUP BY category ORDER BY category ASC"
            ).fetchall()
            categories = {str(r["category"]): int(r["cnt"]) for r in cat_rows}
            total_sessions = int(
                self._conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            )
            total_episodes = int(
                self._conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            )

        db_size_bytes = 0
        if not self._is_memory:
            p = Path(self.db_path)
            if p.exists():
                db_size_bytes = p.stat().st_size

        return {
            "total_memories": total_memories,
            "pinned_memories": pinned_memories,
            "categories": categories,
            "total_sessions": total_sessions,
            "total_episodes": total_episodes,
            "fts_enabled": self._fts_enabled,
            "db_path": self.db_path,
            "db_size_bytes": db_size_bytes,
        }

    def _deterministic_hint_matches(
        self,
        query_hint: str,
        exclude_ids: set[int],
        limit: int = 8,
    ) -> list[MemoryItem]:
        """Pure read-only deterministic lookup for build_epoch_preamble (no time/access mutation)."""
        cleaned = query_hint.strip()
        if not cleaned:
            return []

        candidates: list[tuple[sqlite3.Row, float]] = []
        if self._fts_enabled:
            candidates = self._query_candidates_fts(cleaned, limit, category=None)
        if not candidates:
            candidates = self._query_candidates_fallback(cleaned, limit, category=None)

        items: list[MemoryItem] = []
        for row, text_score in candidates:
            mem_id = int(row["id"])
            if mem_id in exclude_ids:
                continue
            importance = float(row["importance"])
            det_score = 0.70 * text_score + 0.30 * importance
            items.append(self._row_to_item(row, score=det_score))

        items.sort(key=lambda item: (-round(item.score, 6), -item.importance, item.id))
        return items[:limit]

    def build_epoch_preamble(
        self,
        max_chars: int = 1600,
        query_hint: str | None = None,
    ) -> str:
        """Build a deterministic, strictly bounded memory preamble for an epoch boundary.

        CRITICAL KV-CACHE INVARIANT:
        - Never depends on wall-clock `time.time()`.
        - Never mutates `access_count` or any table state.
        - Intended to be called ONLY at session start and after epoch compaction.
        - Guaranteed `len(result) <= max_chars`.
        """
        if max_chars <= 0:
            return ""

        with self._lock:
            pinned_rows = self._conn.execute(
                """
                SELECT * FROM memories
                WHERE pinned = 1
                ORDER BY importance DESC, id ASC
                LIMIT 32
                """
            ).fetchall()
            pinned_items = [self._row_to_item(r) for r in pinned_rows]
            seen_ids = {item.id for item in pinned_items}

            hint_items: list[MemoryItem] = []
            if query_hint and query_hint.strip():
                hint_items = self._deterministic_hint_matches(query_hint, seen_ids, limit=8)
                seen_ids.update(item.id for item in hint_items)

            top_rows = self._conn.execute(
                """
                SELECT * FROM memories
                WHERE pinned = 0
                ORDER BY importance DESC, updated_at DESC, id ASC
                LIMIT 32
                """
            ).fetchall()
            top_items = [
                self._row_to_item(r) for r in top_rows if int(r["id"]) not in seen_ids
            ]

            ep_row = self._conn.execute(
                """
                SELECT id, session_id, epoch, summary, created_at
                FROM episodes
                ORDER BY created_at DESC, id DESC
                LIMIT 1
                """
            ).fetchone()
            last_episode = (
                {
                    "id": int(ep_row["id"]),
                    "session_id": str(ep_row["session_id"]),
                    "epoch": int(ep_row["epoch"]),
                    "summary": str(ep_row["summary"]),
                    "created_at": float(ep_row["created_at"]),
                }
                if ep_row is not None
                else None
            )

        if not pinned_items and not hint_items and not top_items and last_episode is None:
            return ""

        header = "[Persistent Memory]"
        if max_chars <= len(header):
            return header[:max_chars]

        # Reserve a modest budget for the latest session episode so it isn't starved
        # by long lists of unpinned facts.
        episode_block = ""
        if last_episode is not None:
            ep_prefix = f"Last Session (epoch {last_episode['epoch']}):\n- "
            ep_budget = min(360, max(80, max_chars // 4))
            avail_ep_text = ep_budget - len(ep_prefix)
            if avail_ep_text >= 16:
                ep_summary = _truncate_inline(last_episode["summary"], avail_ep_text)
                if ep_summary:
                    episode_block = f"{ep_prefix}{ep_summary}"

        reserved_for_ep = (len(episode_block) + 1) if episode_block else 0
        body_budget = max_chars - len(header) - reserved_for_ep
        if body_budget < 0:
            episode_block = ""
            body_budget = max_chars - len(header)

        lines: list[str] = [header]
        used_chars = len(header)

        def _format_item(item: MemoryItem, max_line_chars: int) -> str:
            key_part = f"{item.key}: " if item.key else ""
            prefix = f"- (#{item.id}) [{item.category}] {key_part}"
            remain = max_line_chars - len(prefix)
            if remain < 8:
                return ""
            return prefix + _truncate_inline(item.content, remain)

        def _append_section(title: str, items: list[MemoryItem], item_cap: int) -> None:
            nonlocal used_chars
            if not items:
                return
            sec_header = f"{title}:"
            # Need room for "\n" + sec_header + "\n" + at least one short item
            section_lines: list[str] = []
            provisional_used = used_chars + 1 + len(sec_header)
            if provisional_used >= len(header) + body_budget:
                return

            for item in items:
                remaining = (len(header) + body_budget) - provisional_used - 1
                if remaining < 24:
                    break
                formatted = _format_item(item, min(item_cap, remaining))
                if not formatted:
                    break
                section_lines.append(formatted)
                provisional_used += 1 + len(formatted)

            if section_lines:
                lines.append(sec_header)
                lines.extend(section_lines)
                used_chars = provisional_used

        _append_section("Pinned", pinned_items, item_cap=240)
        _append_section("Relevant", hint_items, item_cap=200)
        _append_section("Key Facts", top_items, item_cap=200)

        if episode_block:
            remaining_total = max_chars - used_chars - 1
            if remaining_total >= len(episode_block):
                lines.append(episode_block)
            elif remaining_total >= 32:
                lines.append(_truncate_inline(episode_block, remaining_total))

        result = "\n".join(lines)
        if len(result) > max_chars:
            if max_chars <= 3:
                return result[:max_chars]
            return result[: max_chars - 3].rstrip() + "..."
        return result

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
