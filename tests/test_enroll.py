# Unit tests for face enrollment cleanup on initialization failures.

import ai_assistant.vision.enroll as enroll_mod
from ai_assistant.config import Settings
from ai_assistant.device import resolve_hardware


async def test_enroll_user_closes_db_when_init_fails(monkeypatch) -> None:
    # Ensure DB connection is closed even if schema initialization fails before camera setup.
    closed = False

    class _FakeConn:
        async def close(self) -> None:
            nonlocal closed
            closed = True

    class _FakeRepo:
        def __init__(self, conn) -> None:
            pass

        async def init_schema(self) -> None:
            raise RuntimeError("schema failure")

    async def _fake_open_db(path):
        return _FakeConn()

    monkeypatch.setattr(enroll_mod, "open_db", _fake_open_db)
    monkeypatch.setattr(enroll_mod, "Repository", _FakeRepo)

    hw = resolve_hardware("cpu")
    try:
        await enroll_mod.enroll_user("Alice", Settings(_env_file=None), hw)
        raise AssertionError("Expected RuntimeError from init_schema")
    except RuntimeError as exc:
        assert "schema failure" in str(exc)

    assert closed is True
