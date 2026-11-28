"""SQLite connection helper configured for concurrent WAL-mode access."""

from pathlib import Path

import aiosqlite


async def open_db(db_path: Path) -> aiosqlite.Connection:
    """Open an async SQLite connection with WAL mode and foreign keys enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = await aiosqlite.connect(db_path)
    conn.row_factory = aiosqlite.Row

    # WAL allows concurrent readers/writers across vision, audio, and LLM tasks.
    await conn.execute("PRAGMA journal_mode=WAL;")
    await conn.execute("PRAGMA foreign_keys=ON;")
    await conn.execute("PRAGMA busy_timeout=5000;")
    await conn.commit()
    return conn


if __name__ == "__main__":
    import asyncio
    import tempfile

    async def _self_test() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.db"
            conn = await open_db(path)
            async with conn.execute("PRAGMA journal_mode;") as cur:
                row = await cur.fetchone()
                mode = row[0] if row else None
            await conn.close()
            assert mode == "wal", f"Expected WAL mode, got {mode}"
            print(f"connection.py self-test passed (journal_mode={mode}).")

    asyncio.run(_self_test())
