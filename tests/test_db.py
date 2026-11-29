"""Unit tests for SQLite WAL repository."""

from pathlib import Path

import numpy as np

from ai_assistant.db import Repository, open_db


async def test_sqlite_wal_and_crud(tmp_path: Path) -> None:
    conn = await open_db(tmp_path / "assistant.db")
    try:
        async with conn.execute("PRAGMA journal_mode;") as cur:
            row = await cur.fetchone()
            assert row is not None and row[0] == "wal"

        repo = Repository(conn)
        await repo.init_schema()

        uid = await repo.get_or_create_user("Tushar")
        assert uid == await repo.get_or_create_user("Tushar")

        emb = np.ones(512, dtype=np.float32) * 3.0
        await repo.add_face_embedding(uid, emb)
        loaded = await repo.load_all_embeddings()
        assert len(loaded) == 1
        assert loaded[0][1] == "Tushar"
        assert np.isclose(np.linalg.norm(loaded[0][2]), 1.0, atol=1e-5)

        sid = await repo.start_session()
        await repo.log_recognition_event(sid, uid, 92.5, "locked")
        await repo.save_message(sid, "user", "Hello", user_id=uid)
        await repo.save_message(
            sid, "assistant", "Hi Tushar!", user_id=uid, model_used="gemini-2.5-flash", key_slot=0
        )
        history = await repo.get_recent_messages(sid, limit=10)
        assert history == [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi Tushar!"},
        ]
        await repo.end_session(sid)
    finally:
        await conn.close()


async def test_repository_rejects_blank_user_and_zero_embedding(tmp_path: Path) -> None:
    import pytest

    conn = await open_db(tmp_path / "validation.db")
    try:
        repo = Repository(conn)
        await repo.init_schema()
        with pytest.raises(ValueError, match="blank"):
            await repo.get_or_create_user("   ")
        uid = await repo.get_or_create_user("Valid")
        with pytest.raises(ValueError, match="non-zero"):
            await repo.add_face_embedding(uid, np.zeros(512, dtype=np.float32))
    finally:
        await conn.close()


async def test_repository_long_term_memories(tmp_path: Path) -> None:
    conn = await open_db(tmp_path / "memories.db")
    try:
        repo = Repository(conn)
        await repo.init_schema()
        uid = await repo.get_or_create_user("Tushar")

        id1 = await repo.save_memory("Prefers dark theme", user_id=uid)
        id2 = await repo.save_memory("prefers dark theme", user_id=uid)
        assert id1 == id2  # case-insensitive deduplication

        await repo.save_memory("Works on Adam AI", user_id=uid)
        facts = await repo.list_memories(user_id=uid)
        assert facts == ["Works on Adam AI", "Prefers dark theme"]

        deleted = await repo.forget_memory("dark theme", user_id=uid)
        assert deleted == 1
        assert await repo.list_memories(user_id=uid) == ["Works on Adam AI"]
    finally:
        await conn.close()
