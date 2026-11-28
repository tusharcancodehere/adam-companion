# Adam — Your Local Face-Tracking Voice Assistant

Meet **Adam**. When you start the app, Adam opens full-screen with a pair of animated eyes that look at you, follow you as you move, listen when you speak, and answer out loud in a natural human voice.

## What Adam Does
- **Looks at you:** Uses your webcam (`720p @ 30fps`) to recognize your face locally and locks onto the first person he sees—so someone walking behind you won't steal his attention.
- **Shows when he's thinking:** While fetching an answer, Adam's eyes glance up with a gentle thinking animation so you always know he heard you.
- **Listens & speaks naturally:** Listens locally on your machine (`faster-whisper`) and replies out loud (`kokoro-onnx`) without sending your raw mic audio or camera feed to the cloud.
- **Stays online:** Rotates through your Gemini API keys and backup models automatically if one hits a rate limit.
- **Remembers the conversation:** Saves your face profile and chat history in a simple local database (`SQLite`).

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
   - Press **`Q`** or **`Esc`** to close.

## Where Everything Lives
```text
project-ai/
├── docs/                   # Simple guides on how Adam works & troubleshooting
├── models/                 # Local voice files for Kokoro TTS
├── src/ai_assistant/
│   ├── audio/              # Mic listening & voice speaking
│   ├── db/                 # Local SQLite memory
│   ├── llm/                # Gemini connection & backup switching
│   ├── vision/             # Webcam, face matching & RoboEyes screen
│   ├── config.py           # Settings loaded from .env
│   ├── device.py           # Picks GPU (CUDA) if ready, or CPU safely
│   └── main.py             # Starts everything together
└── tests/                  # Automated checks
```

## Want to Learn More?
- [How Adam Works](docs/architecture.md)
- [Setup & Common Fixes](docs/setup-and-troubleshooting.md)
