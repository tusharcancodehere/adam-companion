# Adam — Local Face-Tracking & Voice AI Assistant

**Adam** is a full-screen, interactive AI companion built in Python 3.12. He renders animated **RoboEyes** that smoothly follow the first-seen human on a `720p @ 30fps` camera, listens locally with **Silero VAD + faster-whisper**, responds via a failsafe **Gemini (`google-genai`)** router, speaks with **Kokoro ONNX** neural TTS, and persists history in **SQLite (WAL mode)**.

## Key Features
- **Full-Screen RoboEyes UI:** Smooth gaze tracking, randomized blinking, idle look-around, and animated thinking indicators while gathering API responses.
- **First-Seen Human Recognition:** `InsightFace` (`buffalo_sc`) embeddings + deterministic cosine matching, 2nd-best margin check, EMA confidence smoothing, and hysteresis lock/unlock.
- **CUDA-First with CPU Fallback:** Automatically uses your NVIDIA GPU (`float16` Whisper) via bundled CUDA 12 runtime wheels and falls back cleanly to `cpu / int8` if CUDA is unavailable.
- **Local Voice Pipeline:** `sounddevice` + `silero-vad` + `faster-whisper` STT, paired with `kokoro-onnx` (or `edge-tts` fallback) and mic mute-gating during playback.
- **Failsafe `google-genai` Router:** Rotates across multiple `GEMINI_API_KEYS` on `429` quota limits and cascades down `GEMINI_MODEL_CHAIN`.

## Quickstart

1. **Install tools & dependencies (`mise` + `uv`):**
   ```powershell
   mise install
   uv sync
   ```
2. **Configure `.env`:**
   ```ini
   GEMINI_API_KEYS=your_key_1,your_key_2
   GEMINI_MODEL_CHAIN=gemini-3.8-flash,gemini-3.6-flash,gemini-4-hydrogen,gemini-3.5-flash-lite,gemini-2.5-flash-lite,gemini-2.5-flash
   DEVICE_PREFERENCE=auto
   TTS_ENGINE=kokoro
   ```
3. **Enroll your face:**
   ```powershell
   uv run python -m ai_assistant enroll --name "Tushar"
   ```
4. **Launch Adam (Full-Screen):**
   ```powershell
   uv run python src/ai_assistant/main.py
   ```
   - Press **`C`** to toggle the corner PiP camera + confidence meter HUD.
   - Press **`Q`** or **`Esc`** to exit cleanly.

## Project Structure
```text
project-ai/
├── docs/                   # Architecture & setup documentation
├── models/                 # Local Kokoro ONNX model & voice weights (gitignored)
├── src/ai_assistant/
│   ├── audio/              # Silero VAD + faster-whisper STT & Kokoro/Edge TTS
│   ├── db/                 # SQLite WAL connection & repository
│   ├── llm/                # google-genai key/model failover router & Adam prompts
│   ├── vision/             # 720p30fps camera, InsightFace recognizer, HUD, RoboEyes
│   ├── config.py           # Pydantic settings
│   ├── device.py           # CUDA-first / CPU-fallback hardware resolver
│   └── main.py             # Async orchestrator & CLI entrypoint
└── tests/                  # Pytest unit test suite
```

## Development & Checks
```powershell
uv run pytest -v
uv run ruff check .
```
Each module under `src/ai_assistant/` also includes an `if __name__ == "__main__":` self-test block.

## Further Reading
- [Architecture Overview](docs/architecture.md)
- [Setup & Troubleshooting](docs/setup-and-troubleshooting.md)
