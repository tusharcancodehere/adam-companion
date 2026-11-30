# Unit tests for SpeechListener VAD/barge-in, audio cues, wake/sleep, and lifecycle cleanup.

import asyncio
import threading
import types

import numpy as np

from ai_assistant.audio.listener import SpeechListener
from ai_assistant.audio.sfx import synthesize_cue
from ai_assistant.config import Settings
from ai_assistant.device import HardwareProfile
from ai_assistant.main import (
    _extract_wake_command,
    _EyeTransitionState,
    _is_sleep_phrase,
    _resolve_eye_state,
    run_assistant,
)
from ai_assistant.vision import RecognitionResult


def _make_bare_listener(out_q: asyncio.Queue[str], loop: asyncio.AbstractEventLoop, vad_fn):
    obj = SpeechListener.__new__(SpeechListener)
    obj._model_name = "small.en"
    obj._hardware = HardwareProfile("cpu", "int8", ["CPUExecutionProvider"])
    obj._out_queue = out_q
    obj._loop = loop
    obj._mute_event = threading.Event()
    obj._vad_threshold = 0.5
    obj._silence_chunks_to_end = 2
    obj._on_barge_in = None
    obj._barge_in_rms_threshold = 0.08
    obj._barge_in_streak = 0
    obj._vad = vad_fn
    obj._device = "cpu"
    obj._whisper = None
    obj._audio_q = __import__("queue").Queue()
    obj._running = True
    obj._stream = None
    obj._worker = None
    return obj


async def test_listener_ignores_bad_chunk_and_mic_pop_then_emits() -> None:
    loop = asyncio.get_running_loop()
    out_q: asyncio.Queue[str] = asyncio.Queue()

    class _FakeVad:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, tensor, sr):
            self.calls += 1
            # Chunk 1: single pop; 2..3: silence; 4..9: 6 voiced; 10..11: silence.
            val = 0.9 if (self.calls == 1 or 4 <= self.calls <= 9) else 0.1
            return types.SimpleNamespace(item=lambda: val)

        def reset_states(self) -> None:
            pass

    listener = _make_bare_listener(out_q, loop, _FakeVad())
    transcribed_lengths: list[int] = []

    def _fake_transcribe(audio: np.ndarray) -> None:
        transcribed_lengths.append(len(audio))
        loop.call_soon_threadsafe(out_q.put_nowait, "hello adam")

    listener._transcribe_and_emit = _fake_transcribe  # type: ignore[method-assign]

    # 1. Malformed chunk must not kill worker; 2. 1-chunk pop + 2 silence must not transcribe;
    # 3. 6 voiced + 2 silence must transcribe.
    listener._audio_q.put(np.zeros(256, dtype=np.float32))
    for _ in range(11):
        listener._audio_q.put(np.ones(512, dtype=np.float32) * 0.1)

    t = threading.Thread(target=listener._process_loop, daemon=True)
    t.start()
    text = await asyncio.wait_for(out_q.get(), timeout=2.0)
    listener._running = False
    t.join(timeout=2.0)

    assert text == "hello adam"
    # Only the real 6-voiced + 2-silence (+2 pre-roll) utterance transcribed, not the 1-chunk pop.
    assert len(transcribed_lengths) == 1
    assert transcribed_lengths[0] >= 8 * 512


def test_listener_voice_barge_in_requires_sustained_loud_rms() -> None:
    barge_hits: list[int] = []
    obj = SpeechListener.__new__(SpeechListener)
    obj._mute_event = threading.Event()
    obj._mute_event.set()
    obj._on_barge_in = lambda: barge_hits.append(1)
    obj._barge_in_rms_threshold = 0.08
    obj._barge_in_streak = 0
    obj._audio_q = __import__("queue").Queue()

    quiet = np.ones((512, 1), dtype=np.float32) * 0.01
    loud = np.ones((512, 1), dtype=np.float32) * 0.25
    obj._audio_callback(quiet, 512, None, None)
    obj._audio_callback(loud, 512, None, None)
    obj._audio_callback(loud, 512, None, None)
    assert barge_hits == []
    obj._audio_callback(loud, 512, None, None)
    assert barge_hits == [1]


def test_sfx_and_wake_sleep_helpers() -> None:
    for kind in ("wake", "sleep", "timer", "error"):
        pcm = synthesize_cue(kind)  # type: ignore[arg-type]
        assert pcm.dtype == np.float32 and len(pcm) > 0

    assert _is_sleep_phrase("Go to sleep Adam", "Adam") is True
    assert _is_sleep_phrase("Explain sleep cycles", "Adam") is False
    assert _extract_wake_command("Hey Adam", "Adam") == (True, "")
    assert _extract_wake_command("Hey Adam what time is it", "Adam") == (True, "what time is it")
    assert _extract_wake_command("random chatter", "Adam") == (False, "")

    rec = RecognitionResult(status="locked", user_id=1, name="Tushar", confidence=95.0)
    mood, _, is_spk, is_lst = _resolve_eye_state("sleeping", rec, 1.0, _EyeTransitionState())
    assert mood == "sleepy" and not is_spk and not is_lst


async def test_run_assistant_cleans_up_db_on_startup_error(tmp_path, monkeypatch) -> None:
    import sqlite3

    import ai_assistant.main as main_mod

    monkeypatch.setattr(main_mod, "FaceRecognizer", lambda **kwargs: object())
    monkeypatch.setattr(main_mod, "CameraStream", lambda **kwargs: object())
    monkeypatch.setattr(
        main_mod,
        "SpeechListener",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("mic init boom")),
    )

    db_file = tmp_path / "cleanup.db"
    cfg = Settings(_env_file=None, db_path=db_file, fullscreen_ui=False)

    try:
        await run_assistant(cfg)
    except RuntimeError as exc:
        assert "mic init boom" in str(exc)

    # Session must have ended_at populated even though startup failed before asyncio.wait.
    with sqlite3.connect(db_file) as con:
        row = con.execute("SELECT ended_at FROM sessions LIMIT 1").fetchone()
        assert row is not None and row[0] is not None


def test_run_whisper_filters_noise_hallucinations() -> None:
    obj = SpeechListener.__new__(SpeechListener)

    class _FakeSeg:
        def __init__(self, text: str, no_speech_prob: float = 0.1, avg_logprob: float = -0.2):
            self.text = text
            self.no_speech_prob = no_speech_prob
            self.avg_logprob = avg_logprob

    class _FakeWhisper:
        def __init__(self, segs):
            self._segs = segs

        def transcribe(self, *args, **kwargs):
            return self._segs, None

    obj._whisper = _FakeWhisper([_FakeSeg("and", no_speech_prob=0.1)])
    assert obj._run_whisper(np.zeros(8000, dtype=np.float32)) == ""

    obj._whisper = _FakeWhisper([_FakeSeg("Thank you.", no_speech_prob=0.1)])
    assert obj._run_whisper(np.zeros(8000, dtype=np.float32)) == ""

    obj._whisper = _FakeWhisper([_FakeSeg("Hello Adam", no_speech_prob=0.05)])
    assert obj._run_whisper(np.zeros(16000, dtype=np.float32)) == "Hello Adam"
