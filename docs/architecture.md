# Architecture Overview

Adam runs three decoupled pipelines inside a single `asyncio` process so camera tracking, voice capture, and cloud LLM streaming never block each other.

```mermaid
flowchart LR
    Cam["720p30fps Camera (CAP_DSHOW)"] --> Rec["FaceRecognizer (InsightFace + FaceMatcher)"]
    Rec -->|"Gaze (nx, ny) + State"| Eyes["Full-Screen RoboEyes"]
    Rec -->|"Recognition Events"| DB["SQLite (WAL Mode)"]

    Mic["Mic 16kHz + Silero VAD"] --> STT["faster-whisper (CUDA -> CPU)"]
    STT -->|"UserUtterance"| Orch["Async Voice Loop"]

    Orch <--> DB
    Orch --> Router["GenAIRouter (Key Pool + Model Cascade)"]
    Router -->|"Sentence Chunks"| TTS["Kokoro ONNX / Edge-TTS"]
    TTS -->|"Mute Gate"| Mic
```

## Subsystems

### 1. Vision & RoboEyes (`src/ai_assistant/vision/`)
- **`camera.py`:** Background thread reading `1280x720 @ 30fps` frames into a latest-frame buffer.
- **`recognizer.py`:** Downscales frames to `640x360` for `InsightFace` (`buffalo_sc`), locks onto the **first-seen** face via `select_primary_face()`, and applies cosine threshold, 2nd-best margin, EMA smoothing, and lock/unlock hysteresis.
- **`robo_eyes.py`:** Renders full-screen OLED-style rounded eyes with continuous gaze lerping, randomized blinking, idle look-around, and a `thinking` animation while waiting for Gemini.
- **`hud.py`:** Optional corner PiP overlay (`[C]` key) showing the live confidence meter, FPS, compute device, and active model.

### 2. Audio (`src/ai_assistant/audio/`)
- **`listener.py`:** Streams 16 kHz mono audio through `silero-vad` and transcribes speech locally with `faster-whisper`. Automatically mutes while Adam is speaking and hot-swaps to `cpu / int8` if a CUDA runtime error occurs.
- **`speaker.py`:** Splits streamed LLM tokens at sentence boundaries (`SentenceStreamSplitter`) and plays audio in worker threads via `asyncio.to_thread()` using `kokoro-onnx` (or `edge-tts` fallback).

### 3. LLM Router (`src/ai_assistant/llm/`)
- **`router.py`:** Cycles through `GEMINI_API_KEYS` (putting `429` keys on cooldown and disabling `401`/`403` keys) and cascades through `GEMINI_MODEL_CHAIN` on exhaustion or `5xx` errors.
- **`prompts.py`:** Injects the locked user's name and enforces concise, spoken-word formatting for TTS.

### 4. Persistence (`src/ai_assistant/db/`)
- **`connection.py` & `repository.py`:** Async `aiosqlite` with `PRAGMA journal_mode=WAL;` storing `users`, `face_embeddings`, `sessions`, `recognition_events`, and `messages` (with `model_used`, `key_slot`, and `latency_ms` telemetry).
