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


async def test_speak_stream_interrupt_does_not_deadlock_when_pcm_q_full(monkeypatch) -> None:
    # Ensure barge-in when pcm_q is full does not hang waiting on _synth_worker.
    import threading

    speaker = SpeechSpeaker(engine="edge")
    interrupt_event = threading.Event()

    async def _fake_synth(text: str):
        return np.ones((2400, 1), dtype=np.float32), 24000

    monkeypatch.setattr(speaker, "_synthesize", _fake_synth)

    class _InterruptStream:
        def __init__(self, *args, **kwargs) -> None:
            self.writes = 0

        def start(self) -> None:
            pass

        def write(self, data: np.ndarray) -> None:
            self.writes += 1
            if self.writes == 1:
                # Trigger barge-in after first chunk while _synth_worker fills pcm_q.
                interrupt_event.set()

        def stop(self) -> None:
            pass

        def close(self) -> None:
            pass

    import ai_assistant.audio.speaker as speaker_mod

    monkeypatch.setattr(speaker_mod.sd, "OutputStream", _InterruptStream)

    q: asyncio.Queue[str | None] = asyncio.Queue()
    for i in range(10):
        await q.put(f"Sentence {i}.")
    await q.put(None)

    await asyncio.wait_for(
        speaker.speak_stream(q, interrupt_event=interrupt_event),
        timeout=2.0,
    )
    assert not speaker._mute_event.is_set()


async def test_speak_stream_synth_error_unblocks_play_worker(monkeypatch) -> None:
    # Ensure a synthesis exception still sends the None sentinel so _play_worker exits.
    speaker = SpeechSpeaker(engine="edge")

    async def _failing_synth(text: str):
        raise RuntimeError("tts network error")

    monkeypatch.setattr(speaker, "_synthesize", _failing_synth)

    q: asyncio.Queue[str | None] = asyncio.Queue()
    await q.put("Hello world.")
    await q.put(None)

    try:
        await asyncio.wait_for(speaker.speak_stream(q), timeout=2.0)
        raise AssertionError("Expected RuntimeError from _synthesize")
    except RuntimeError as exc:
        assert "tts network error" in str(exc)
    assert not speaker._mute_event.is_set()


async def test_speak_stream_cancellation_unmutes(monkeypatch) -> None:
    # Ensure cancelling speak_stream unblocks _play_worker and clears _mute_event.
    speaker = SpeechSpeaker(engine="edge")
    q: asyncio.Queue[str | None] = asyncio.Queue()

    task = asyncio.create_task(speaker.speak_stream(q))
    await asyncio.sleep(0.05)
    task.cancel()
    try:
        await asyncio.wait_for(task, timeout=2.0)
    except asyncio.CancelledError:
        pass
    assert not speaker._mute_event.is_set()


def test_play_cue_forwards_blocking_flag(monkeypatch) -> None:
    # Ensure play_cue passes the blocking flag through to sounddevice.play.
    import ai_assistant.audio.sfx as sfx_mod

    seen: list[bool] = []

    def _fake_play(pcm, sr, blocking=False):
        seen.append(blocking)

    monkeypatch.setattr(sfx_mod.sd, "play", _fake_play)
    sfx_mod.play_cue("timer", enabled=True, blocking=True)
    sfx_mod.play_cue("wake", enabled=True, blocking=False)
    assert seen == [True, False]
