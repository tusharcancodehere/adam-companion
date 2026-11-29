# Unit tests for config hex parsing and streaming TTS error/stereo handling.

import asyncio

import numpy as np

from ai_assistant.audio.speaker import SpeechSpeaker
from ai_assistant.config import Settings
from ai_assistant.main import _is_quit_phrase


def test_settings_invalid_eye_color_falls_back_cleanly() -> None:
    cfg = Settings(_env_file=None, eye_color_hex="#ZZZZZZ")
    assert cfg.eye_color_bgr == (255, 232, 56)


async def test_speak_stream_does_not_deadlock_when_playback_fails(monkeypatch) -> None:
    speaker = SpeechSpeaker(engine="edge")

    async def _fake_synth(text: str):
        # Return stereo audio to verify mono downmix path too.
        return np.ones((100, 2), dtype=np.float32), 24000

    monkeypatch.setattr(speaker, "_synthesize", _fake_synth)

    class _BoomStream:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def start(self) -> None:
            pass

        def write(self, data: np.ndarray) -> None:
            assert data.shape == (100, 1)
            raise RuntimeError("audio device disconnected")

        def stop(self) -> None:
            pass

        def close(self) -> None:
            pass

    import ai_assistant.audio.speaker as speaker_mod

    monkeypatch.setattr(speaker_mod.sd, "OutputStream", _BoomStream)

    q: asyncio.Queue[str | None] = asyncio.Queue()
    for i in range(8):
        await q.put(f"Sentence {i}.")
    await q.put(None)

    try:
        await asyncio.wait_for(speaker.speak_stream(q), timeout=2.0)
    except RuntimeError as exc:
        assert "disconnected" in str(exc)


def test_is_quit_phrase_matches_farewells_and_ignores_sentences() -> None:
    for phrase in ("ok bye", "Okay, bye Adam!", "Bye Adam.", "goodbye", "See you later", "quit"):
        assert _is_quit_phrase(phrase, "Adam") is True

    for non_quit in (
        "Tell me what goodbye means",
        "I am going to say bye to my friend later",
        "Do not exit yet",
        "",
    ):
        assert _is_quit_phrase(non_quit, "Adam") is False
