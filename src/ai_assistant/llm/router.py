"""Resilient google-genai router with API key rotation and model cascade fallback."""

import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import errors, types


@dataclass(slots=True)
class KeySlot:
    """Tracks health and cooldown state for one Gemini API key."""

    index: int
    api_key: str
    client: Any
    cooldown_until: float = 0.0
    invalid: bool = False

    def is_healthy(self, now: float) -> bool:
        return not self.invalid and now >= self.cooldown_until


@dataclass(slots=True)
class ModelTelemetry:
    """Metadata about which model and key slot served a response."""

    model_used: str
    key_slot: int
    latency_ms: float
    fallback_count: int


def _classify_error(exc: Exception) -> str:
    """Classify API errors into 'quota', 'auth', or 'transient'."""
    code = getattr(exc, "code", None)
    msg = str(exc).lower()
    if code in (401, 403) or "api_key_invalid" in msg or "permission" in msg:
        return "auth"
    if code == 429 or "resource_exhausted" in msg or "quota" in msg or "rate" in msg:
        return "quota"
    return "transient"


class GenAIRouter:
    """Streams responses from google-genai with automatic key and model failover."""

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
        self.active_model = self._models[0]

    async def stream_response(
        self,
        contents: list[dict[str, object]],
        system_prompt: str,
        telemetry_out: dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        """Yield text chunks from the first healthy (model, key) pair; fail over cleanly."""
        if not self._slots:
            yield "No Gemini API keys are configured yet. Please add one to your dot env file."
            return

        start = time.perf_counter()
        fallbacks = 0

        for model in self._models:
            now = time.monotonic()
            healthy_slots = [s for s in self._slots if s.is_healthy(now)]
            if not healthy_slots:
                continue

            for slot in healthy_slots:
                emitted_any = False
                try:
                    stream = await slot.client.aio.models.generate_content_stream(
                        model=model,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            temperature=0.7,
                        ),
                    )
                    async for chunk in stream:
                        text = getattr(chunk, "text", None)
                        if text:
                            emitted_any = True
                            yield text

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
                        return

                    fallbacks += 1
                    kind = _classify_error(exc)
                    print(f"[Router] {model} (key #{slot.index}) failed ({kind}): {exc}")
                    if kind == "auth":
                        slot.invalid = True
                    elif kind == "quota":
                        slot.cooldown_until = time.monotonic() + self._cooldown_seconds
                    # Continue to next healthy key, or next model if all keys fail.
                    continue

        if telemetry_out is not None:
            telemetry_out["telemetry"] = ModelTelemetry(
                model_used="offline-fallback",
                key_slot=-1,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                fallback_count=fallbacks,
            )
        yield "All Gemini models and keys are temporarily busy. Give me just a moment."


if __name__ == "__main__":
    import asyncio

    class _FakeQuotaError(Exception):
        code = 429

    class _FakeChunk:
        def __init__(self, text: str) -> None:
            self.text = text

    class _FakeModels:
        def __init__(self, should_fail: bool) -> None:
            self._should_fail = should_fail

        async def generate_content_stream(self, **kwargs):
            if self._should_fail:
                raise _FakeQuotaError("429 RESOURCE_EXHAUSTED")

            async def _gen():
                yield _FakeChunk("Backup key ")
                yield _FakeChunk("worked cleanly.")

            return _gen()

    class _FakeClient:
        def __init__(self, should_fail: bool) -> None:
            self.aio = type("AIO", (), {"models": _FakeModels(should_fail)})()

    async def _self_test() -> None:
        router = GenAIRouter(
            api_keys=["bad-key", "good-key"],
            model_chain=["gemini-2.5-flash", "gemini-2.5-flash-lite"],
            client_factory=lambda k: _FakeClient(should_fail=(k == "bad-key")),
        )
        meta: dict[str, Any] = {}
        chunks = [
            c
            async for c in router.stream_response(
                contents=[{"role": "user", "parts": [{"text": "Hi"}]}],
                system_prompt="Be brief.",
                telemetry_out=meta,
            )
        ]
        assert "".join(chunks) == "Backup key worked cleanly."
        assert meta["telemetry"].key_slot == 1
        assert meta["telemetry"].fallback_count == 1
        print("router.py self-test passed:", meta["telemetry"])

    asyncio.run(_self_test())
