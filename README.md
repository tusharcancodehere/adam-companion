# Adam — Your Local Face-Tracking Voice Assistant

Meet **Adam**. When you start the app, Adam opens full-screen with a pair of animated eyes that look at you, follow you as you move, listen when you speak, and answer out loud in a natural human voice.

## What Adam Does
- **Looks at you:** Uses your webcam (`720p @ 30fps`) to recognize your face locally on CUDA (`InsightFace`) and locks onto the first person he sees—so someone walking behind you won't steal his attention.
- **Expressive native-Hz eyes:** Renders full-screen `RoboEyes` at your monitor's refresh rate (`>= 60 Hz`), glancing up while thinking, animating audio bars when speaking, and reacting to recognition and timers.
- **Listens & speaks naturally:** Listens locally on CUDA (`faster-whisper` with pre-roll Silero VAD) and streams replies sentence-by-sentence (`kokoro-onnx` locally, or `edge-tts` cloud fallback if local voice files aren't present), with subtle synthesized audio cues (`sfx.py`).
- **Hands-free Jarvis flow:** Interrupt Adam anytime with **`Space`** or sustained speech (barge-in), put him on standby (*"Go to sleep"* → sleepy eyes), wake him (*"Hey Adam"*), or exit by voice (*"ok bye"*, *"bye adam"*).
- **Jarvis tools, vision & OS actions:** Checks the local date/time, PC CPU/RAM/GPU/battery status, live web search, countdown timers, **on-demand webcam vision** (*"What am I holding?"*), and configurable app/URL launching in `src/ai_assistant/config.py`.
- **Stays online:** Rotates through your Gemini API keys and backup models with per-`(model, key)` cooldown isolation if one hits a rate limit.
- **Cross-session memory:** Saves your face profile, session chat history, and **long-term user facts** (`remember_fact` / `recall_facts` / `forget_fact`) locally in `SQLite` (`data/assistant.db`).

## Get Started in 4 Steps

1. **Install Python & packages:**
   ```powershell
   mise install
   uv sync
   ```
2. **Create `.env` from `.env.example` and add your Gemini API key(s):**
   ```powershell
   Copy-Item .env.example .env
   ```
3. **Introduce yourself (one-time face scan):**
   ```powershell
   uv run adam enroll --name "Tushar"
   ```
4. **Wake Adam up:**
   ```powershell
   uv run adam
   ```
   - Press **`Space`** while Adam is speaking to interrupt immediately (or speak loudly for voice barge-in).
   - Press **`C`** anytime to peek at the camera view & recognition confidence in the corner.
   - Press **`Q`** / **`Esc`**, or say **"ok bye"** / **"bye adam"** to close.

## Where Everything Lives
```text
project-ai/
├── .github/workflows/ci.yml # Automated Ruff + pytest CI
├── docs/                    # Architecture & setup/troubleshooting guides
├── models/                  # Local voice files for Kokoro TTS
├── src/ai_assistant/
│   ├── audio/               # Mic listening (VAD + Whisper), streaming TTS & audio FX
│   ├── db/                  # Local SQLite memory (sessions, faces, long-term facts)
│   ├── llm/                 # Gemini router (tool calling + vision + failover) & prompts
│   ├── tools/               # Jarvis tools (time, system, web, timers, vision, OS actions)
│   ├── vision/              # Webcam, InsightFace matching & RoboEyes renderer
│   ├── config.py            # Settings & editable OS-action allowlist (loaded from .env)
│   ├── device.py            # Picks GPU (CUDA 12) if ready, or falls back to CPU safely
│   └── main.py              # Starts all async loops together
└── tests/                   # Automated pytest suite (49 tests)
```

## Want to Learn More?
- [How Adam Works](docs/architecture.md)
- [Setup & Common Fixes](docs/setup-and-troubleshooting.md)
