# Human-like neural TTS speaker (kokoro-onnx primary, edge-tts fallback).

import asyncio
import contextlib
import io
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import edge_tts
import numpy as np
import sounddevice as sd
import soundfile as sf

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class SentenceStreamSplitter:
    # Buffers streamed LLM text tokens and yields complete sentences for low-latency TTS.

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, chunk: str) -> list[str]:
        # Append a text chunk and return any completed sentences.
        self._buffer += chunk
        parts = _SENTENCE_SPLIT_RE.split(self._buffer)
        if len(parts) <= 1:
            return []
        self._buffer = parts[-1]
        return [p.strip() for p in parts[:-1] if p.strip()]

    def flush(self) -> str:
        # Return any remaining buffered text at the end of a response.
        rem = self._buffer.strip()
        self._buffer = ""
        return rem


class SpeechSpeaker:
    # Synthesizes engaging, natural speech and gates the mic during playback.

    def __init__(
        self,
        engine: Literal["kokoro", "edge"] = "kokoro",
        kokoro_voice: str = "am_michael",
        edge_voice: str = "en-US-AndrewMultilingualNeural",
        kokoro_model_path: Path = Path("models/kokoro-v1.0.onnx"),
        kokoro_voices_path: Path = Path("models/voices-v1.0.bin"),
        mute_event: threading.Event | None = None,
        onnx_providers: list[str] | None = None,
    ) -> None:
        self._engine = engine
        self._kokoro_voice = kokoro_voice
        self._edge_voice = edge_voice
        self._mute_event = mute_event or threading.Event()
        self._kokoro = None

        if engine == "kokoro" and kokoro_model_path.exists() and kokoro_voices_path.exists():
            import onnxruntime as ort
            from kokoro_onnx import Kokoro

            providers = onnx_providers or ["CPUExecutionProvider"]
            if hasattr(Kokoro, "from_session"):
                session = ort.InferenceSession(str(kokoro_model_path), providers=providers)
                self._kokoro = Kokoro.from_session(session, str(kokoro_voices_path))
            else:
                self._kokoro = Kokoro(str(kokoro_model_path), str(kokoro_voices_path))

    async def speak(
        self,
        text: str,
        on_playback_start: Callable[[], None] | None = None,
    ) -> None:
        # Synthesize first; trigger on_playback_start only when audio actually begins playing
        clean = text.strip()
        if not clean:
            return

        self._mute_event.set()
        try:
            pcm = await self._synthesize(clean)
            if pcm is not None:
                samples, sample_rate = pcm
                if on_playback_start is not None:
                    on_playback_start()
                await asyncio.to_thread(self._play_blocking, samples, sample_rate)
        finally:
            self._mute_event.clear()

    async def speak_stream(
        self,
        sentences: asyncio.Queue[str | None],
        on_playback_start: Callable[[], None] | None = None,
        interrupt_event: threading.Event | None = None,
    ) -> None:
        # Pipeline synthesis & playback over a single OutputStream so sentences flow with zero gap.
        pcm_q: asyncio.Queue[tuple[np.ndarray, int] | None] = asyncio.Queue(maxsize=4)
        abort_play = threading.Event()

        def _is_aborted() -> bool:
            return abort_play.is_set() or (interrupt_event is not None and interrupt_event.is_set())

        async def _synth_worker() -> None:
            cancelled = False
            try:
                while not _is_aborted():
                    sentence = await sentences.get()
                    if sentence is None or _is_aborted():
                        break
                    clean = sentence.strip()
                    if not clean:
                        continue
                    pcm = await self._synthesize(clean)
                    if pcm is not None and not _is_aborted():
                        await pcm_q.put(pcm)
            except asyncio.CancelledError:
                cancelled = True
                return
            finally:
                # Always send None sentinel on normal exit or error so _play_worker never deadlocks.
                if not cancelled and not _is_aborted():
                    await pcm_q.put(None)

        def _play_worker(loop: asyncio.AbstractEventLoop) -> None:
            stream: sd.OutputStream | None = None
            stream_sr = 0
            started = False
            try:
                while not _is_aborted():
                    fut = asyncio.run_coroutine_threadsafe(pcm_q.get(), loop)
                    item = fut.result()
                    if item is None or _is_aborted():
                        break
                    samples, sr = item
                    if samples.ndim == 2:
                        samples = samples.mean(axis=1)
                    if stream is None or sr != stream_sr:
                        if stream is not None:
                            stream.stop()
                            stream.close()
                        stream = sd.OutputStream(samplerate=sr, channels=1, dtype="float32")
                        stream.start()
                        stream_sr = sr
                    if not started:
                        started = True
                        if on_playback_start is not None:
                            loop.call_soon_threadsafe(on_playback_start)
                    # Write in ~100ms chunks so barge-in / Space interrupt stops promptly.
                    mono = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1, 1)
                    chunk_sz = max(1024, sr // 10)
                    for i in range(0, len(mono), chunk_sz):
                        if _is_aborted():
                            break
                        stream.write(mono[i : i + chunk_sz])
            finally:
                if stream is not None:
                    stream.stop()
                    stream.close()

        def _drain_pcm_q() -> None:
            while not pcm_q.empty():
                try:
                    pcm_q.get_nowait()
                except asyncio.QueueEmpty:
                    break

        self._mute_event.set()
        loop = asyncio.get_running_loop()
        synth_task = asyncio.create_task(_synth_worker())
        play_fut = loop.run_in_executor(None, _play_worker, loop)
        clean_exit = False
        try:
            # Shield play_fut so cancellation unblocks _play_worker instead of leaking the thread.
            await asyncio.shield(play_fut)
            # Skip awaiting synth_task on abort because it may be blocked on a full pcm_q.
            if not _is_aborted():
                await synth_task
            clean_exit = True
        except BaseException:
            # Drain pcm_q and push None sentinel so _play_worker exits and releases OutputStream.
            abort_play.set()
            _drain_pcm_q()
            with contextlib.suppress(asyncio.QueueFull):
                pcm_q.put_nowait(None)
            await asyncio.gather(play_fut, return_exceptions=True)
            raise
        finally:
            abort_play.set()
            if not synth_task.done():
                synth_task.cancel()
            _drain_pcm_q()
            await asyncio.gather(synth_task, return_exceptions=True)
            try:
                if clean_exit:
                    # Brief post-playback tail guard so speaker room echo isn't captured as speech.
                    await asyncio.sleep(0.18)
            finally:
                # Always unmute even if cancelled during the tail sleep.
                self._mute_event.clear()

    async def _synthesize(self, text: str) -> tuple[np.ndarray, int] | None:
        # Synthesize text with local Kokoro ONNX when available, falling back to Edge TTS.
        if self._kokoro is not None:
            samples, sample_rate = await asyncio.to_thread(
                self._kokoro.create,
                text,
                voice=self._kokoro_voice,
                speed=1.05,
                lang="en-us",
            )
            return np.asarray(samples, dtype=np.float32), int(sample_rate)

        communicate = edge_tts.Communicate(text, self._edge_voice, rate="+6%")
        audio_bytes = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_bytes.extend(chunk["data"])
        if not audio_bytes:
            return None
        samples, sample_rate = sf.read(io.BytesIO(bytes(audio_bytes)), dtype="float32")
        return np.asarray(samples, dtype=np.float32), int(sample_rate)

    @staticmethod
    def _play_blocking(samples: np.ndarray, sample_rate: int) -> None:
        sd.play(samples, sample_rate)
        sd.wait()


if __name__ == "__main__":
    splitter = SentenceStreamSplitter()
    out = splitter.feed("Hey Tushar! I'm online and ")
    out += splitter.feed("ready to help. What are we building?")
    tail = splitter.flush()
    if tail:
        out.append(tail)
    assert out == [
        "Hey Tushar!",
        "I'm online and ready to help.",
        "What are we building?",
    ], f"Unexpected split: {out}"
    print("speaker.py self-test passed:", out)
