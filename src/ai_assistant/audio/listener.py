# Continuous microphone listener using Silero VAD and faster-whisper (CUDA -> CPU).

import asyncio
import collections
import queue
import threading
from collections.abc import Callable

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from silero_vad import load_silero_vad

from ai_assistant.device import HardwareProfile, resolve_hardware

_NOISE_HALLUCINATIONS = frozenset(
    {
        "and",
        "the",
        "you",
        "uh",
        "um",
        "ah",
        "oh",
        "thanks for watching",
        "thank you for watching",
        "subscribe",
    }
)


class SpeechListener:
    # Captures 16 kHz mic audio, segments speech with Silero VAD, and transcribes locally.

    SAMPLE_RATE = 16000
    CHUNK_SAMPLES = 512  # 32 ms at 16 kHz, required by Silero VAD
    PRE_ROLL_CHUNKS = 6  # ~192 ms pre-speech ring buffer so first syllables aren't clipped
    MIN_VOICED_CHUNKS = 5  # ~160 ms of actual voiced audio required (ignores clicks/pops)
    MAX_SPEECH_CHUNKS = int(30.0 * SAMPLE_RATE / CHUNK_SAMPLES)  # 30s hard cap per utterance

    def __init__(
        self,
        model_name: str,
        hardware: HardwareProfile,
        out_queue: asyncio.Queue[str],
        loop: asyncio.AbstractEventLoop,
        mute_event: threading.Event,
        vad_threshold: float = 0.5,
        silence_chunks_to_end: int = 16,  # ~512 ms of silence ends an utterance cleanly
        on_barge_in: Callable[[], None] | None = None,
        barge_in_rms_threshold: float = 0.08,
    ) -> None:
        self._model_name = model_name
        self._hardware = hardware
        self._out_queue = out_queue
        self._loop = loop
        self._mute_event = mute_event
        self._vad_threshold = vad_threshold
        self._silence_chunks_to_end = silence_chunks_to_end
        self._on_barge_in = on_barge_in
        self._barge_in_rms_threshold = barge_in_rms_threshold
        self._barge_in_streak = 0

        self._vad = load_silero_vad()
        self._device = hardware.device
        try:
            self._whisper = WhisperModel(
                model_name,
                device=hardware.device,
                compute_type=hardware.whisper_compute_type,
            )
        except RuntimeError as exc:
            if hardware.device == "cuda":
                print(f"[Listener] Whisper CUDA init failed ({exc}); falling back to CPU int8...")
                self._device = "cpu"
                self._whisper = WhisperModel(model_name, device="cpu", compute_type="int8")
            else:
                raise

        self._audio_q: queue.Queue[np.ndarray] = queue.Queue()
        self._running = False
        self._stream: sd.InputStream | None = None
        self._worker: threading.Thread | None = None

    def start(self) -> None:
        # Start the microphone stream and transcription worker thread.
        if self._running:
            return
        stream = sd.InputStream(
            samplerate=self.SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=self.CHUNK_SAMPLES,
            callback=self._audio_callback,
        )
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        self._stream = stream
        self._running = True
        self._worker = threading.Thread(target=self._process_loop, daemon=True)
        self._worker.start()

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if self._mute_event.is_set():
            if self._on_barge_in is not None:
                rms = float(np.sqrt(np.mean(np.square(indata[:, 0]))))
                if rms >= self._barge_in_rms_threshold:
                    self._barge_in_streak += 1
                    if self._barge_in_streak >= 3:
                        self._barge_in_streak = 0
                        self._on_barge_in()
                else:
                    self._barge_in_streak = 0
            return
        self._barge_in_streak = 0
        self._audio_q.put(indata[:, 0].copy())

    def _process_loop(self) -> None:
        import torch

        pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=self.PRE_ROLL_CHUNKS)
        speech_buffer: list[np.ndarray] = []
        in_speech = False
        silence_count = 0
        voiced_count = 0

        def _reset_vad() -> None:
            if hasattr(self._vad, "reset_states"):
                self._vad.reset_states()

        def _flush_speech() -> None:
            nonlocal in_speech, silence_count, voiced_count
            has_enough_speech = voiced_count >= self.MIN_VOICED_CHUNKS
            audio = np.concatenate(speech_buffer) if has_enough_speech and speech_buffer else None
            speech_buffer.clear()
            pre_roll.clear()
            in_speech = False
            silence_count = 0
            voiced_count = 0
            _reset_vad()
            if audio is None:
                return
            try:
                self._transcribe_and_emit(audio)
            except Exception as exc:
                print(f"[Listener] Transcription error (ignored): {exc}")

        while self._running:
            try:
                chunk = self._audio_q.get(timeout=0.2)
            except queue.Empty:
                continue

            if self._mute_event.is_set():
                if speech_buffer or in_speech or pre_roll:
                    speech_buffer.clear()
                    pre_roll.clear()
                    in_speech = False
                    silence_count = 0
                    voiced_count = 0
                    _reset_vad()
                continue

            if len(chunk) != self.CHUNK_SAMPLES:
                continue

            try:
                prob = float(self._vad(torch.from_numpy(chunk), self.SAMPLE_RATE).item())
            except Exception as exc:
                print(f"[Listener] VAD chunk error (ignored): {exc}")
                _reset_vad()
                continue

            if prob >= self._vad_threshold:
                if not in_speech:
                    speech_buffer.extend(pre_roll)
                    pre_roll.clear()
                    in_speech = True
                silence_count = 0
                voiced_count += 1
                speech_buffer.append(chunk)
                if len(speech_buffer) >= self.MAX_SPEECH_CHUNKS:
                    _flush_speech()
            elif in_speech:
                speech_buffer.append(chunk)
                silence_count += 1
                if (
                    silence_count >= self._silence_chunks_to_end
                    or len(speech_buffer) >= self.MAX_SPEECH_CHUNKS
                ):
                    _flush_speech()
            else:
                pre_roll.append(chunk)

    def _run_whisper(self, audio: np.ndarray) -> str:
        # Pad with 100ms silence on both ends so Whisper doesn't clip edge phonemes.
        pad = np.zeros(int(self.SAMPLE_RATE * 0.1), dtype=np.float32)
        padded = np.concatenate([pad, audio, pad])
        segments, _ = self._whisper.transcribe(
            padded,
            beam_size=3,
            vad_filter=False,
            language="en",
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
        )
        kept: list[str] = []
        for seg in segments:
            if getattr(seg, "no_speech_prob", 0.0) > 0.55:
                continue
            if getattr(seg, "avg_logprob", 0.0) < -1.0:
                continue
            txt = seg.text.strip()
            if txt:
                kept.append(txt)
        result = " ".join(kept).strip()
        norm = result.lower().strip(".,!? ")
        if norm in _NOISE_HALLUCINATIONS:
            return ""
        if norm == "thank you" and len(audio) < int(self.SAMPLE_RATE * 0.75):
            return ""
        return result

    def _transcribe_and_emit(self, audio: np.ndarray) -> None:
        # Ignore tiny accidental clicks under 0.35s
        if len(audio) < int(self.SAMPLE_RATE * 0.35):
            return

        try:
            text = self._run_whisper(audio)
        except RuntimeError as exc:
            msg = str(exc).lower()
            if self._device == "cuda" and any(k in msg for k in ("cublas", "cudnn", "cuda")):
                print(f"[Listener] CUDA error ({exc}); hot-swapping Whisper to CPU int8...")
                self._device = "cpu"
                self._whisper = WhisperModel(self._model_name, device="cpu", compute_type="int8")
                text = self._run_whisper(audio)
            else:
                raise

        if text:
            self._loop.call_soon_threadsafe(self._out_queue.put_nowait, text)

    def stop(self) -> None:
        # Stop microphone capture and worker thread.
        self._running = False
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if self._worker is not None:
            self._worker.join(timeout=2.0)
            self._worker = None


if __name__ == "__main__":
    hw = resolve_hardware("auto")
    print(
        f"listener.py self-test: Whisper target device={hw.device}, "
        f"compute_type={hw.whisper_compute_type}, chunk={SpeechListener.CHUNK_SAMPLES}"
    )
