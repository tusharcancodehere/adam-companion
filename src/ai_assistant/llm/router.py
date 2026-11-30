# Resilient google-genai router with API key rotation and model cascade fallback.

import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import errors, types

_QUOTA_RE = re.compile(r"\b(rate[- _]?limit(?:ed|s)?|quota|too many requests)\b")
_KEY_INVALID_RE = re.compile(r"\b(api[_ ]key[_ ]invalid|api key not valid|invalid api key)\b")


@dataclass(slots=True)
class KeySlot:
    # Tracks auth state for one Gemini API key; cooldowns are per (model, slot) in the router.
    index: int
    api_key: str
    client: Any
    invalid: bool = False


@dataclass(slots=True)
class ModelTelemetry:
    # Metadata about which model and key slot served a response.
    model_used: str
    key_slot: int
    latency_ms: float
    fallback_count: int
    partial: bool = False


def _classify_error(exc: Exception) -> str:
    # Classify API errors into 'auth', 'quota', 'model_denied', or 'transient'.
    code = getattr(exc, "code", None)
    msg = str(exc).lower()
    if code == 401 or _KEY_INVALID_RE.search(msg) or "unauthenticated" in msg:
        return "auth"
    if code == 403 or "permission_denied" in msg or "permission denied" in msg:
        return "model_denied"
    if code == 429 or "resource_exhausted" in msg or _QUOTA_RE.search(msg):
        return "quota"
    return "transient"


class GenAIRouter:
    # Streams responses from google-genai with automatic key and model failover.

    def __init__(
        self,
        api_keys: list[str],
        model_chain: list[str],
        cooldown_seconds: float = 60.0,
        client_factory: Callable[[str], Any] | None = None,
    ) -> None:
        if not model_chain:
            raise ValueError("model_chain must contain at least one Gemini model name.")

        factory = client_factory or (
            lambda key: genai.Client(
                api_key=key,
                http_options=types.HttpOptions(api_version="v1beta"),
            )
        )
        self._slots = [
            KeySlot(index=i, api_key=key, client=factory(key))
            for i, key in enumerate(api_keys)
            if key.strip()
        ]
        self._models = list(model_chain)
        self._cooldown_seconds = cooldown_seconds
        # Per (model_name, slot_index) cooldown — a 429 on model A never blocks model B.
        self._cooldowns: dict[tuple[str, int], float] = {}
        self.active_model = self._models[0]

    def _slot_ok(self, model: str, slot: KeySlot, now: float) -> bool:
        # Slot is usable when not globally invalid and not on cooldown for this specific model.
        return not slot.invalid and now >= self._cooldowns.get((model, slot.index), 0.0)

    async def stream_response(
        self,
        contents: list[Any],
        system_prompt: str,
        telemetry_out: dict[str, Any] | None = None,
        tools: list[Any] | None = None,
        tool_executor: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
    ) -> AsyncIterator[str]:
        # Yield text chunks from the first healthy (model, key) pair; handle tool calls & failover.
        if not self._slots:
            if telemetry_out is not None:
                telemetry_out["telemetry"] = ModelTelemetry(
                    model_used="no-keys",
                    key_slot=-1,
                    latency_ms=0.0,
                    fallback_count=0,
                )
            yield "No Gemini API keys are configured yet. Please add one to your dot env file."
            return

        start = time.perf_counter()
        fallbacks = 0
        cfg_kwargs: dict[str, Any] = {"system_instruction": system_prompt, "temperature": 0.7}
        if tools:
            cfg_kwargs["tools"] = tools

        for model in self._models:
            now = time.monotonic()
            healthy_slots = [s for s in self._slots if self._slot_ok(model, s, now)]
            if not healthy_slots:
                continue

            for slot in healthy_slots:
                emitted_any = False
                working_contents = list(contents)
                try:
                    max_hops = 4
                    for hop in range(max_hops + 1):
                        pending_calls: list[Any] = []
                        model_parts: list[Any] = []
                        hop_cfg = dict(cfg_kwargs)
                        # Drop tools on the final hop so the model synthesizes a text reply.
                        if hop == max_hops:
                            hop_cfg.pop("tools", None)
                        stream = await slot.client.aio.models.generate_content_stream(
                            model=model,
                            contents=working_contents,
                            config=types.GenerateContentConfig(**hop_cfg),
                        )
                        async for chunk in stream:
                            fcs = getattr(chunk, "function_calls", None)
                            if fcs:
                                pending_calls.extend(fcs)
                                cands = getattr(chunk, "candidates", None) or []
                                if cands and getattr(cands[0], "content", None):
                                    model_parts.extend(cands[0].content.parts or [])
                                continue
                            # Read text parts directly to avoid SDK non-text warnings.
                            cands = getattr(chunk, "candidates", None) or []
                            if cands and getattr(cands[0], "content", None):
                                for part in cands[0].content.parts or []:
                                    p_text = getattr(part, "text", None)
                                    if p_text and not getattr(part, "thought", False):
                                        emitted_any = True
                                        yield p_text
                            else:
                                text = getattr(chunk, "text", None)
                                if text:
                                    emitted_any = True
                                    yield text

                        if not pending_calls or tool_executor is None:
                            break

                        if not model_parts:
                            model_parts = [
                                types.Part.from_function_call(
                                    name=fc.name, args=dict(fc.args or {})
                                )
                                for fc in pending_calls
                            ]
                        working_contents.append(types.Content(role="model", parts=model_parts))

                        response_parts: list[Any] = []
                        for fc in pending_calls:
                            result = await tool_executor(fc.name, dict(fc.args or {}))
                            response_parts.append(
                                types.Part.from_function_response(name=fc.name, response=result)
                            )
                        working_contents.append(types.Content(role="user", parts=response_parts))

                    self.active_model = model
                    if telemetry_out is not None:
                        telemetry_out["telemetry"] = ModelTelemetry(
                            model_used=model,
                            key_slot=slot.index,
                            latency_ms=(time.perf_counter() - start) * 1000.0,
                            fallback_count=fallbacks,
                        )
                    return

                except (errors.APIError, Exception) as exc:
                    if emitted_any:
                        # Avoid duplicating partial speech if stream dropped mid-sentence.
                        if telemetry_out is not None:
                            telemetry_out["telemetry"] = ModelTelemetry(
                                model_used=model,
                                key_slot=slot.index,
                                latency_ms=(time.perf_counter() - start) * 1000.0,
                                fallback_count=fallbacks,
                                partial=True,
                            )
                        return

                    fallbacks += 1
                    kind = _classify_error(exc)
                    print(f"[Router] {model} (key #{slot.index}) failed ({kind}): {exc}")
                    if kind == "auth":
                        # Key is dead for all models — mark globally invalid.
                        slot.invalid = True
                    elif kind in ("quota", "model_denied"):
                        # Cooldown is per (model, slot) — backup models are unaffected.
                        self._cooldowns[(model, slot.index)] = (
                            time.monotonic() + self._cooldown_seconds
                        )
                    continue

        if telemetry_out is not None:
            telemetry_out["telemetry"] = ModelTelemetry(
                model_used="offline-fallback",
                key_slot=-1,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                fallback_count=fallbacks,
            )
        yield "All Gemini models and keys are temporarily busy. Give me just a moment."

    async def analyze_image(
        self,
        image_bytes: bytes,
        prompt: str,
        mime_type: str = "image/jpeg",
    ) -> str:
        # Inspect a single webcam frame using the same model/key cascade.
        if not self._slots:
            return "No Gemini API keys are configured."

        contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    types.Part.from_text(text=prompt),
                ],
            )
        ]
        for model in self._models:
            now = time.monotonic()
            for slot in (s for s in self._slots if self._slot_ok(model, s, now)):
                try:
                    resp = await slot.client.aio.models.generate_content(
                        model=model,
                        contents=contents,
                        config=types.GenerateContentConfig(temperature=0.3),
                    )
                    text = getattr(resp, "text", None)
                    if text:
                        return text.strip()
                except (errors.APIError, Exception) as exc:
                    kind = _classify_error(exc)
                    if kind == "auth":
                        slot.invalid = True
                    elif kind in ("quota", "model_denied"):
                        self._cooldowns[(model, slot.index)] = (
                            time.monotonic() + self._cooldown_seconds
                        )
                    continue
        return "Could not analyze the camera image right now."


if __name__ == "__main__":
    import asyncio

    class _Err(Exception):
        def __init__(self, code: int, msg: str) -> None:
            super().__init__(msg)
            self.code = code

    class _Chunk:
        def __init__(self, text: str) -> None:
            self.text = text

    def _make_client(key: str, behavior: dict[tuple[str, str], str]):  # type: ignore[return]
        class _Models:
            async def generate_content_stream(self, model: str, **kwargs):
                outcome = behavior[(key, model)]
                if outcome.startswith("4") or outcome.startswith("5"):
                    raise _Err(int(outcome), outcome)

                async def _gen():
                    yield _Chunk(outcome)

                return _gen()

        return type("Client", (), {"aio": type("AIO", (), {"models": _Models()})()})()

    async def _self_test() -> None:
        # Test 1: 429 on k1/m1 → k2/m1 succeeds; k1 stays usable for m2.
        beh1 = {("k1", "m1"): "429", ("k2", "m1"): "ok-k2", ("k1", "m2"): "ok-m2"}
        r1 = GenAIRouter(
            api_keys=["k1", "k2"],
            model_chain=["m1", "m2"],
            client_factory=lambda k: _make_client(k, beh1),
        )
        meta: dict[str, Any] = {}
        out = "".join([c async for c in r1.stream_response([], "", telemetry_out=meta)])
        assert out == "ok-k2", f"expected ok-k2 got {out!r}"
        assert meta["telemetry"].key_slot == 1
        assert meta["telemetry"].model_used == "m1"

        # Test 2: all keys on m1 hit 429 → router falls to m2 with same key.
        beh2 = {("k1", "m1"): "429", ("k1", "m2"): "fallback-model"}
        r2 = GenAIRouter(
            api_keys=["k1"],
            model_chain=["m1", "m2"],
            client_factory=lambda k: _make_client(k, beh2),
        )
        meta2: dict[str, Any] = {}
        out2 = "".join([c async for c in r2.stream_response([], "", telemetry_out=meta2)])
        assert out2 == "fallback-model", f"expected fallback-model got {out2!r}"
        assert meta2["telemetry"].model_used == "m2"

        print("router.py self-test passed:", meta["telemetry"], meta2["telemetry"])

    asyncio.run(_self_test())
