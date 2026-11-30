# Synthesized subtle Jarvis UI audio cues (zero external audio files required).

import contextlib
from typing import Literal

import numpy as np
import sounddevice as sd

CueKind = Literal["wake", "sleep", "timer", "error"]
_SAMPLE_RATE = 24000

_CUE_NOTES: dict[CueKind, list[tuple[float, float]]] = {
    "wake": [(523.25, 0.08), (783.99, 0.11)],
    "sleep": [(659.25, 0.09), (440.0, 0.13)],
    "timer": [(880.0, 0.08), (1174.66, 0.12), (880.0, 0.08)],
    "error": [(261.63, 0.10), (196.0, 0.14)],
}


def synthesize_cue(kind: CueKind, volume: float = 0.12) -> np.ndarray:
    # Build a soft sine-harmonic chime with smooth fade-in/out envelopes.
    parts: list[np.ndarray] = []
    for freq, dur in _CUE_NOTES[kind]:
        n = int(_SAMPLE_RATE * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        wave = 0.75 * np.sin(2.0 * np.pi * freq * t) + 0.25 * np.sin(4.0 * np.pi * freq * t)
        fade = max(1, int(n * 0.15))
        env = np.ones(n, dtype=np.float32)
        env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
        parts.append((wave * env * volume).astype(np.float32))
    return np.concatenate(parts)


def play_cue(kind: CueKind, enabled: bool = True, blocking: bool = False) -> None:
    # Pass blocking=True on a worker thread inside tts_lock so speech doesn't cut off the chime.
    if not enabled:
        return
    pcm = synthesize_cue(kind)
    with contextlib.suppress(Exception):
        sd.play(pcm, _SAMPLE_RATE, blocking=blocking)


if __name__ == "__main__":
    for k in ("wake", "sleep", "timer", "error"):
        arr = synthesize_cue(k)  # type: ignore[arg-type]
        assert arr.dtype == np.float32 and len(arr) > 0
    print("sfx.py self-test passed.")
