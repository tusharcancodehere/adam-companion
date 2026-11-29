# Adam — Your Local Face-Tracking Voice Assistant

Meet **Adam**. When you start the app, Adam opens full-screen with a pair of animated eyes that look at you, follow you as you move, listen when you speak, and answer out loud in a natural human voice.

## What Adam Does
- **Looks at you:** Uses your webcam (`720p @ 30fps`) to recognize your face locally on CUDA (`InsightFace`) and locks onto the first person he sees—so someone walking behind you won't steal his attention.
- **Expressive native-Hz eyes:** Renders full-screen `RoboEyes` at your monitor's refresh rate (`>= 60 Hz`), glancing up while thinking, animating audio bars when speaking, and reacting to recognition and timers.
- **Listens & speaks naturally:** Listens locally on CUDA (`faster-whisper` with pre-roll Silero VAD) and streams replies sentence-by-sentence (`kokoro-onnx` locally, or `edge-tts` cloud fallback if local voice files aren't present).
- **Jarvis tools & configurable OS actions:** Checks the local date/time, PC CPU/RAM/GPU/battery status, quick web facts, countdown timers, and opens allowlisted apps or URLs—controlled directly from `src/ai_assistant/config.py`.
- **Stays online:** Rotates through your Gemini API keys and backup models with per-`(model, key)` cooldown isolation if one hits a rate limit.
- **Remembers the conversation:** Saves your face profile and session chat history locally in `SQLite` (`data/assistant.db`).

## Get Started in 4 Steps

1. **Install Python & packages:**
   ```powershell
   mise install
   uv sync
   ```
2. **Add your Gemini API key(s) in `.env`:**
   ```ini
   GEMINI_API_KEYS=your_key_1,your_key_2
   ```
3. **Introduce yourself (one-time face scan):**
   ```powershell
   uv run python -m ai_assistant enroll --name "Tushar"
   ```
4. **Wake Adam up:**
   ```powershell
   uv run python src/ai_assistant/main.py
   ```
   - Press **`C`** anytime to peek at the camera view & recognition confidence in the corner.
   - Press **`Q`** / **`Esc`**, or say **"ok bye"** / **"bye adam"** to close.

## Where Everything Lives
```text
project-ai/
├── docs/                   # Architecture & setup/troubleshooting guides
├── models/                 # Local voice files for Kokoro TTS
├── src/ai_assistant/
│   ├── audio/              # Mic listening (Silero VAD + Whisper) & streaming TTS
│   ├── db/                 # Local SQLite memory
│   ├── llm/                # Gemini router (tool calling + key/model failover) & prompts
│   ├── tools/              # Jarvis real-time tools (time, system, web, timers, OS actions)
│   ├── vision/             # Webcam, InsightFace matching & RoboEyes renderer
│   ├── config.py           # Settings & editable OS-action allowlist (loaded from .env)
│   ├── device.py           # Picks GPU (CUDA 12) if ready, or falls back to CPU safely
│   └── main.py             # Starts all async loops together
└── tests/                  # Automated pytest suite
```

## Want to Learn More?
- [How Adam Works](docs/architecture.md)
- [Setup & Common Fixes](docs/setup-and-troubleshooting.md)
