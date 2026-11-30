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


async def test_router_executes_tool_call_and_streams_final_reply() -> None:
    calls_seen: list[tuple[str, dict[str, Any]]] = []

    class _FakeFC:
        def __init__(self, name: str, args: dict[str, Any]) -> None:
            self.name = name
            self.args = args

    class _ToolChunk:
        def __init__(self, text: str | None = None, fcs: list[Any] | None = None) -> None:
            self.text = text
            self.function_calls = fcs
            self.candidates = []

    class _ToolModels:
        def __init__(self) -> None:
            self.turn = 0

        async def generate_content_stream(self, model: str, contents: list[Any], **kwargs):
            self.turn += 1
            if self.turn == 1:

                async def _gen1():
                    yield _ToolChunk(fcs=[_FakeFC("get_current_datetime", {})])

                return _gen1()

            async def _gen2():
                yield _ToolChunk(text="It is 11:30 AM.")

            return _gen2()

    client = type("Client", (), {"aio": type("AIO", (), {"models": _ToolModels()})()})()
    router = GenAIRouter(api_keys=["k1"], model_chain=["m1"], client_factory=lambda _: client)

    async def _exec(name: str, args: dict[str, Any]) -> dict[str, Any]:
        calls_seen.append((name, args))
        return {"ok": True, "time": "11:30 AM"}

    out = "".join(
        [
            c
            async for c in router.stream_response(
                [{"role": "user", "parts": [{"text": "What time is it?"}]}],
                "sys",
                tools=["dummy-tool"],
                tool_executor=_exec,
            )
        ]
    )
    assert calls_seen == [("get_current_datetime", {})]
    assert out == "It is 11:30 AM."


async def test_router_drops_tools_on_final_hop() -> None:
    # Verify that after max_hops tool rounds, the final hop omits tools and yields text.
    seen_tools: list[Any] = []

    class _FakeFC:
        def __init__(self, name: str, args: dict[str, Any]) -> None:
            self.name = name
            self.args = args

    class _ToolChunk:
        def __init__(self, text: str | None = None, fcs: list[Any] | None = None) -> None:
            self.text = text
            self.function_calls = fcs
            self.candidates = []

    class _LoopingModels:
        def __init__(self) -> None:
            self.turn = 0

        async def generate_content_stream(self, model, contents, config):
            self.turn += 1
            seen_tools.append(getattr(config, "tools", None))
            if self.turn <= 4:
                turn_idx = self.turn

                async def _tool_gen():
                    yield _ToolChunk(fcs=[_FakeFC("ping", {"hop": turn_idx})])

                return _tool_gen()

            async def _final_gen():
                yield _ToolChunk(text="Final synthesized answer.")

            return _final_gen()

    client = type("Client", (), {"aio": type("AIO", (), {"models": _LoopingModels()})()})()
    router = GenAIRouter(api_keys=["k1"], model_chain=["m1"], client_factory=lambda _: client)

    async def _exec(name: str, args: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}

    out = "".join(
        [
            c
            async for c in router.stream_response(
                [{"role": "user", "parts": [{"text": "Loop tools"}]}],
                "sys",
                tools=["dummy-tool"],
                tool_executor=_exec,
            )
        ]
    )
    assert len(seen_tools) == 5
    assert all(t == ["dummy-tool"] for t in seen_tools[:4])
    assert seen_tools[4] is None
    assert out == "Final synthesized answer."
