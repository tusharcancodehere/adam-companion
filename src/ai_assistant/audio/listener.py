"""Continuous microphone listener using Silero VAD and faster-whisper (CUDA -> CPU)."""

import asyncio
import queue
import threading

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from silero_vad import load_silero_vad

from ai_assistant.device import HardwareProfile, resolve_hardware


class SpeechListener:
    """Captures 16 kHz mic audio, segments speech with Silero VAD, and transcribes locally."""

    SAMPLE_RATE = 16000
    CHUNK_SAMPLES = 512  # 32 ms at 16 kHz, required by Silero VAD

    def __init__(
        self,
        model_name: str,
        hardware: HardwareProfile,
        out_queue: asyncio.Queue[str],
        loop: asyncio.AbstractEventLoop,
        mute_event: threading.Event,
        vad_threshold: float = 0.5,
        silence_chunks_to_end: int = 10,  # ~320 ms of silence ends an utterance snappily
    ) -> None:
        self._model_name = model_name
        self._hardware = hardware
        self._out_queue = out_queue
        self._loop = loop
        self._mute_event = mute_event
        self._vad_threshold = vad_threshold
        self._silence_chunks_to_end = silence_chunks_to_end

        self._vad = load_silero_vad()
        self._device = hardware.device
        self._whisper = WhisperModel(
            model_name,
            device=hardware.device,
            compute_type=hardware.whisper_compute_type,
        )

        self._audio_q: queue.Queue[np.ndarray] = queue.Queue()
        self._running = False
        self._stream: sd.InputStream | None = None
        self._worker: threading.Thread | None = None

    def start(self) -> None:
        """Start the microphone stream and transcription worker thread."""
        if self._running:
            return
        self._running = True
        self._stream = sd.InputStream(
            samplerate=self.SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=self.CHUNK_SAMPLES,
            callback=self._audio_callback,
        )
        self._stream.start()
        self._worker = threading.Thread(target=self._process_loop, daemon=True)
        self._worker.start()

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if self._mute_event.is_set():
            return
        self._audio_q.put(indata[:, 0].copy())

    def _process_loop(self) -> None:
        import torch

        speech_buffer: list[np.ndarray] = []
        in_speech = False
        silence_count = 0

        while self._running:
            try:
                chunk = self._audio_q.get(timeout=0.2)
            except queue.Empty:
                continue

            if self._mute_event.is_set():
                speech_buffer.clear()
                in_speech = False
                silence_count = 0
                continue

            prob = float(self._vad(torch.from_numpy(chunk), self.SAMPLE_RATE).item())

            if prob >= self._vad_threshold:
                in_speech = True
                silence_count = 0
                speech_buffer.append(chunk)
            elif in_speech:
                speech_buffer.append(chunk)
                silence_count += 1
                if silence_count >= self._silence_chunks_to_end:
                    audio = np.concatenate(speech_buffer)
                    speech_buffer.clear()
                    in_speech = False
                    silence_count = 0
                    try:
                        self._transcribe_and_emit(audio)
                    except Exception as exc:
                        print(f"[Listener] Transcription error (ignored): {exc}")

    def _run_whisper(self, audio: np.ndarray) -> str:
        segments, _ = self._whisper.transcribe(
            audio,
            beam_size=1,
            vad_filter=False,
            language="en",
        )
        return " ".join(seg.text.strip() for seg in segments).strip()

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
        """Stop microphone capture and worker thread."""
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
