"""Repository for users, face embeddings, sessions, recognition events, and messages."""

from datetime import UTC, datetime
from typing import Any

import aiosqlite
import numpy as np


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


class Repository:
    """Thin async data-access layer over SQLite."""

    def __init__(self, conn: aiosqlite.Connection) -> None:
        self._conn = conn

    async def init_schema(self) -> None:
        """Create required tables if they do not already exist."""
        await self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS face_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                embedding BLOB NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at TEXT NOT NULL,
                ended_at TEXT
            );

            CREATE TABLE IF NOT EXISTS recognition_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
                confidence REAL NOT NULL,
                status TEXT NOT NULL,
                timestamp TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                model_used TEXT,
                key_slot INTEGER,
                latency_ms REAL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS user_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
                fact TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        await self._conn.commit()

    async def get_or_create_user(self, name: str) -> int:
        # Return existing user ID or create a new user record.
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("User name cannot be blank.")
        async with self._conn.execute("SELECT id FROM users WHERE name = ?", (clean_name,)) as cur:
            row = await cur.fetchone()
            if row is not None:
                return int(row["id"])

        cur = await self._conn.execute(
            "INSERT INTO users (name, created_at) VALUES (?, ?)",
            (clean_name, _utc_now()),
        )
        await self._conn.commit()
        return int(cur.lastrowid)

    async def add_face_embedding(self, user_id: int, embedding: np.ndarray) -> None:
        # Store a normalized float32 face embedding vector for a user.
        vec = np.asarray(embedding, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm <= 0.0:
            raise ValueError("Face embedding must be finite and non-zero.")
        vec = vec / norm

        await self._conn.execute(
            "INSERT INTO face_embeddings (user_id, embedding, created_at) VALUES (?, ?, ?)",
            (user_id, vec.tobytes(), _utc_now()),
        )
        await self._conn.commit()

    async def load_all_embeddings(self) -> list[tuple[int, str, np.ndarray]]:
        """Load all enrolled (user_id, name, float32_embedding) tuples."""
        query = """
            SELECT u.id AS user_id, u.name AS name, f.embedding AS embedding
            FROM face_embeddings f
            JOIN users u ON u.id = f.user_id
        """
        results: list[tuple[int, str, np.ndarray]] = []
        async with self._conn.execute(query) as cur:
            async for row in cur:
                vec = np.frombuffer(row["embedding"], dtype=np.float32).copy()
                results.append((int(row["user_id"]), str(row["name"]), vec))
        return results

    async def start_session(self) -> int:
        """Create a new conversation session and return its ID."""
        cur = await self._conn.execute(
            "INSERT INTO sessions (started_at) VALUES (?)", (_utc_now(),)
        )
        await self._conn.commit()
        return int(cur.lastrowid)

    async def end_session(self, session_id: int) -> None:
        """Mark a conversation session as ended."""
        await self._conn.execute(
            "UPDATE sessions SET ended_at = ? WHERE id = ?", (_utc_now(), session_id)
        )
        await self._conn.commit()

    async def log_recognition_event(
        self,
        session_id: int,
        user_id: int | None,
        confidence: float,
        status: str,
    ) -> None:
        """Record a face recognition state transition."""
        await self._conn.execute(
            """
            INSERT INTO recognition_events (session_id, user_id, confidence, status, timestamp)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, user_id, confidence, status, _utc_now()),
        )
        await self._conn.commit()

    async def save_message(
        self,
        session_id: int,
        role: str,
        content: str,
        user_id: int | None = None,
        model_used: str | None = None,
        key_slot: int | None = None,
        latency_ms: float | None = None,
    ) -> None:
        """Persist a user or assistant turn along with API telemetry."""
        await self._conn.execute(
            """
            INSERT INTO messages
                (session_id, user_id, role, content, model_used, key_slot, latency_ms, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (session_id, user_id, role, content, model_used, key_slot, latency_ms, _utc_now()),
        )
        await self._conn.commit()

    async def get_recent_messages(self, session_id: int, limit: int = 12) -> list[dict[str, str]]:
        """Return the most recent messages for a session in chronological order."""
        query = """
            SELECT role, content
            FROM messages
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
        """
        rows: list[dict[str, str]] = []
        async with self._conn.execute(query, (session_id, limit)) as cur:
            async for row in cur:
                rows.append({"role": str(row["role"]), "content": str(row["content"])})
        rows.reverse()
        return rows

    async def save_memory(self, fact: str, user_id: int | None = None) -> int:
        # Persist a long-term user fact, deduplicating case-insensitively.
        clean = " ".join(fact.strip().split())
        if not clean:
            raise ValueError("Memory fact cannot be blank.")
        if user_id is None:
            q = "SELECT id FROM user_memories WHERE user_id IS NULL AND LOWER(fact) = LOWER(?)"
            params: tuple[Any, ...] = (clean,)
        else:
            q = "SELECT id FROM user_memories WHERE user_id = ? AND LOWER(fact) = LOWER(?)"
            params = (user_id, clean)
        async with self._conn.execute(q, params) as cur:
            existing = await cur.fetchone()
            if existing is not None:
                return int(existing["id"])

        cur = await self._conn.execute(
            "INSERT INTO user_memories (user_id, fact, created_at) VALUES (?, ?, ?)",
            (user_id, clean, _utc_now()),
        )
        await self._conn.commit()
        return int(cur.lastrowid)

    async def list_memories(self, user_id: int | None = None, limit: int = 12) -> list[str]:
        # Return long-term facts for the active user (plus global facts), newest first.
        if user_id is None:
            query = "SELECT fact FROM user_memories WHERE user_id IS NULL ORDER BY id DESC LIMIT ?"
            params: tuple[Any, ...] = (limit,)
        else:
            query = (
                "SELECT fact FROM user_memories "
                "WHERE user_id = ? OR user_id IS NULL ORDER BY id DESC LIMIT ?"
            )
            params = (user_id, limit)
        facts: list[str] = []
        async with self._conn.execute(query, params) as cur:
            async for row in cur:
                facts.append(str(row["fact"]))
        return facts

    async def forget_memory(self, keyword: str, user_id: int | None = None) -> int:
        # Remove stored facts matching keyword; returns number of rows deleted.
        clean = keyword.strip()
        if not clean:
            return 0
        pattern = f"%{clean}%"
        if user_id is None:
            cur = await self._conn.execute(
                "DELETE FROM user_memories WHERE user_id IS NULL AND fact LIKE ?",
                (pattern,),
            )
        else:
            cur = await self._conn.execute(
                "DELETE FROM user_memories WHERE (user_id = ? OR user_id IS NULL) AND fact LIKE ?",
                (user_id, pattern),
            )
        await self._conn.commit()
        return int(cur.rowcount or 0)


if __name__ == "__main__":
    import asyncio
    import tempfile
    from pathlib import Path

    from ai_assistant.db.connection import open_db

    async def _self_test() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            conn = await open_db(Path(tmp) / "repo_test.db")
            repo = Repository(conn)
            await repo.init_schema()

            uid = await repo.get_or_create_user("Tushar")
            emb = np.ones(512, dtype=np.float32)
            await repo.add_face_embedding(uid, emb)
            loaded = await repo.load_all_embeddings()
            assert len(loaded) == 1 and loaded[0][1] == "Tushar"

            sid = await repo.start_session()
            await repo.log_recognition_event(sid, uid, 0.92, "locked")
            await repo.save_message(sid, "user", "Hello AI", user_id=uid)
            await repo.save_message(
                sid, "assistant", "Hello Tushar!", model_used="gemini-2.5-flash", key_slot=0
            )
            msgs = await repo.get_recent_messages(sid)
            assert len(msgs) == 2 and msgs[1]["content"] == "Hello Tushar!"
            await repo.end_session(sid)
            await conn.close()
            print("repository.py self-test passed.")

    asyncio.run(_self_test())
