# Unit tests for GenAIRouter key rotation and model cascade.

from typing import Any

from ai_assistant.llm.router import GenAIRouter, _classify_error


class _Err(Exception):
    def __init__(self, code: int, msg: str) -> None:
        super().__init__(msg)
        self.code = code


class _Chunk:
    def __init__(self, text: str) -> None:
        self.text = text


def _make_client(key: str, behavior: dict[tuple[str, str], str]):
    class _Models:
        async def generate_content_stream(self, model: str, **kwargs):
            outcome = behavior[(key, model)]
            if outcome == "429":
                raise _Err(429, "RESOURCE_EXHAUSTED")
            if outcome == "401":
                raise _Err(401, "API_KEY_INVALID")
            if outcome == "503":
                raise _Err(503, "UNAVAILABLE")

            async def _gen():
                yield _Chunk(outcome)

            return _gen()

    return type("Client", (), {"aio": type("AIO", (), {"models": _Models()})()})()


async def test_router_rotates_key_on_quota() -> None:
    behavior = {
        ("k1", "m1"): "429",
        ("k2", "m1"): "Hello from k2!",
    }
    router = GenAIRouter(
        api_keys=["k1", "k2"],
        model_chain=["m1", "m2"],
        client_factory=lambda k: _make_client(k, behavior),
    )
    meta: dict[str, Any] = {}
    out = "".join([c async for c in router.stream_response([], "sys", telemetry_out=meta)])
    assert out == "Hello from k2!"
    assert meta["telemetry"].key_slot == 1
    assert meta["telemetry"].model_used == "m1"
    assert meta["telemetry"].fallback_count == 1


async def test_router_cascades_to_backup_model() -> None:
    behavior = {
        ("k1", "m1"): "503",
        ("k1", "m2"): "Fallback model reply",
    }
    router = GenAIRouter(
        api_keys=["k1"],
        model_chain=["m1", "m2"],
        client_factory=lambda k: _make_client(k, behavior),
    )
    meta: dict[str, Any] = {}
    out = "".join([c async for c in router.stream_response([], "sys", telemetry_out=meta)])
    assert out == "Fallback model reply"
    assert meta["telemetry"].model_used == "m2"
    assert meta["telemetry"].fallback_count == 1


async def test_router_quota_cooldown_is_per_model() -> None:
    # 429 on (k1, m1) must NOT put k1 on cooldown for m2.
    behavior = {
        ("k1", "m1"): "429",
        ("k2", "m1"): "429",
        ("k1", "m2"): "k1 works on m2",
        ("k2", "m2"): "k2 works on m2",
    }
    router = GenAIRouter(
        api_keys=["k1", "k2"],
        model_chain=["m1", "m2"],
        client_factory=lambda k: _make_client(k, behavior),
    )
    meta: dict[str, Any] = {}
    out = "".join([c async for c in router.stream_response([], "sys", telemetry_out=meta)])
    assert out == "k1 works on m2", f"got {out!r}"
    assert meta["telemetry"].model_used == "m2"
    # Both k1 and k2 failed on m1, so fallback_count == 2 before m2 succeeds with k1.
    assert meta["telemetry"].fallback_count == 2


def test_classify_error_avoids_false_positives() -> None:
    # "generateContent" and "temperature" contain "rate" as substring — must be 'transient'.
    assert _classify_error(RuntimeError("Model not found for generateContent")) == "transient"
    assert _classify_error(RuntimeError("Invalid temperature parameter")) == "transient"
    assert _classify_error(RuntimeError("429 RESOURCE_EXHAUSTED: rate limit")) == "quota"
    assert _classify_error(_Err(403, "Model access permission denied")) == "model_denied"
    assert _classify_error(_Err(401, "API_KEY_INVALID")) == "auth"


async def test_router_empty_keys_sets_telemetry() -> None:
    router = GenAIRouter(api_keys=[], model_chain=["m1"])
    meta: dict[str, Any] = {}
    out = "".join([c async for c in router.stream_response([], "sys", telemetry_out=meta)])
    assert "No Gemini API keys" in out
    assert meta["telemetry"].model_used == "no-keys"
