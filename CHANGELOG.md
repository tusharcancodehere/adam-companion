# Changelog

## Unreleased

### Added
- **Wake / Sleep Mode:** Voice commands (*"Go to sleep"* → `sleepy` eyes; *"Hey Adam"* / *"Wake up"* to resume, including inline queries like *"Hey Adam what time is it"*).
- **Interruptible Speech (Barge-In):** Press `Space` during playback or speak loudly (`enable_voice_barge_in`) to interrupt Adam mid-sentence cleanly.
- **Subtle Jarvis Audio FX (`src/ai_assistant/audio/sfx.py`):** Synthesized `wake`, `sleep`, `timer`, and `error` chimes.
- **Cross-Session Long-Term Memory:** `user_memories` SQLite table + `remember_fact` / `recall_facts` / `forget_fact` tools injected into Adam's system prompt.
- **On-Demand Webcam Vision:** `look_at_camera` tool + `GenAIRouter.analyze_image` for live JPEG frame inspection.
- **Upgraded Web Search:** Google News RSS for live news/headlines + DuckDuckGo Instant Answer and HTML results fallback.
- **Whisper Noise Filtering:** Filters high `no_speech_prob` / low `avg_logprob` segments and short phantom noise hallucinations.
- **Hardened Concurrency & Reliability (`BUG-A`..`BUG-J`):** Fixed `speak_stream` abort/error/cancel deadlocks (`_drain_pcm_q`, guaranteed `None` sentinel, shielded echo tail + guaranteed `_mute_event.clear()`), serialized all TTS/cue playback via `_speak_locked`, guarded `turn_done` callbacks, fixed `c_ubyte` desktop battery detection, resolved `.cmd` shims via `shutil.which`, forced final text synthesis at `max_hops`, and hardened `enroll_user` cleanup.
- **Repo & DevOps Polish:** Added `.env.example`, MIT `LICENSE`, `.github/workflows/ci.yml`, `adam` CLI entrypoint, configurable `vad_threshold`/`silence_chunks_to_end`, `#` comments across all Python files, and expanded tests (49 tests).

## v0.1.0-beta.1 (2026-11-29)

First public beta release of **Adam Companion** (`adam-companion`).

### Highlights
- **144 Hz Expressive RoboEyes (`src/ai_assistant/vision/robo_eyes.py`):** Native monitor refresh-rate rendering (`>= 60 Hz`) with ROI-only compositing, 9 moods, 9 animations, smooth gaze tracking, and synced speaking/listening indicators.
- **CUDA Face Recognition & User Locking (`src/ai_assistant/vision/recognizer.py`):** Local `InsightFace` (`buffalo_sc`) on `CUDAExecutionProvider` with temporal hysteresis for missed frames and stranger unlocking, plus interactive face enrollment (`enroll`).
- **Low-Latency Voice Pipeline (`src/ai_assistant/audio/`):**
  - **STT (`listener.py`):** Local `faster-whisper` (`small.en`, `float16` on CUDA with CPU `int8` fallback), Silero VAD with `~192 ms` pre-roll buffer, minimum voiced-frame gating, `beam_size=3`, and hands-free voice quit commands (`"ok bye"`, `"bye adam"`, etc.).
  - **Streaming TTS (`speaker.py`):** `SentenceStreamSplitter` + continuous `sd.OutputStream` via `kokoro-onnx` on CUDA (or `edge-tts` fallback) with `180 ms` post-playback echo guard.
- **Resilient Gemini Router (`src/ai_assistant/llm/router.py`):** Multi-key rotation and model cascade fallback with per-`(model, key_slot)` quota cooldown isolation and multi-turn `function_calls` tool execution.
- **Jarvis Milestone 1 Tools (`src/ai_assistant/tools/system.py` & `src/ai_assistant/config.py`):** Real-time local date/time, CPU/RAM/GPU/battery telemetry, DuckDuckGo web search, async countdown timers with spoken + `wink` alerts, and config-gated `open_url` / `open_application` allowlist.
- **Local SQLite Memory (`src/ai_assistant/db/repository.py`):** WAL-mode SQLite persistence for users, normalized face embeddings, sessions, recognition events, and conversation history.

### Verification
- `ruff format --check .` & `ruff check .` passing
- `pytest -v`: 31/31 unit tests passing
