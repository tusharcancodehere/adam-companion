# How Adam Works

Instead of doing one thing at a time (which would make the eyes freeze while he thinks or talks), Adam runs three independent loops side by side:

```mermaid
flowchart LR
    Cam["Webcam (720p)"] --> Eyes["Face Match + RoboEyes Screen"]
    Eyes --> DB["SQLite Memory"]

    Mic["Microphone"] --> Listen["Speech to Text (Local)"]
    Listen --> Brain["Gemini Router (Tools + Backups)"]
    Brain <--> Tools["Jarvis Tools & OS Guardrails"]
    Brain <--> DB
    Brain --> Speak["Streaming Voice Output"]
    Speak -. "Mutes mic + 180ms echo tail" .-> Mic
```

## The 5 Parts in Plain English

### 1. Eyes & Face Memory (`src/ai_assistant/vision/`)
- **Camera (`camera.py`):** Grabs fresh `720p` frames in the background so the screen stays smooth.
- **Face Match (`recognizer.py`):** Recognizes *who* you are locally on CUDA (`InsightFace`) and locks onto the first person he sees. Uses hysteresis for both brief missed frames and consecutive stranger frames so a single jittery frame doesn't break lock, while strangers unlock cleanly.
- **RoboEyes (`robo_eyes.py`):** Draws Adam's full-screen eyes at your monitor's native refresh rate (`>= 60 Hz`)—blinking naturally, following your movement, glancing around when idle, and showing thinking/speaking/mood animations.

### 2. Ears & Voice (`src/ai_assistant/audio/`)
- **Ears (`listener.py`):** Uses a `~192 ms` pre-roll buffer with Silero VAD, requires at least `~160 ms` of voiced audio (ignoring mic pops/clicks), and transcribes locally with `faster-whisper` (`beam_size=3` + silence padding). Automatically falls back from CUDA to CPU if CUDA libraries are unavailable.
- **Voice (`speaker.py`):** `SentenceStreamSplitter` feeds completed sentences into `speak_stream()`, playing audio over a single continuous `sd.OutputStream` with zero inter-sentence gaps and a `180 ms` post-playback echo guard before unmuting the mic. Uses `kokoro-onnx` locally on CUDA/CPU, or `edge-tts` if local voice files aren't present.

### 3. Thinking, Tool Calling & Backup Keys (`src/ai_assistant/llm/`)
- **Router (`router.py`):** Streams responses from Gemini, executes multi-turn `function_calls` via `JarvisToolkit`, and tracks rate-limit cooldowns per `(model, key_slot)` so a `429` on one model never blocks backup models.
- **Personality (`prompts.py`):** Keeps Adam's replies concise, conversational, and free of markdown symbols for clean TTS playback.

### 4. Jarvis Tools & Guardrails (`src/ai_assistant/tools/` & `config.py`)
- **Toolkit (`tools/system.py`):** Provides `get_current_datetime`, `get_system_status` (CPU/RAM/GPU/battery), `web_search`, `set_timer` (with spoken + `wink` expiry alerts), `open_url` (`http`/`https` only), and `open_application` (allowlisted apps via `shell=False`).
- **Config Policy (`config.py`):** Lets you toggle OS actions (`enable_os_actions`, `allow_open_urls`, `allow_open_apps`, `allow_timers`, `allow_web_search`) and edit `allowed_apps` directly in code or `.env`.

### 5. Local Memory (`src/ai_assistant/db/`)
- **SQLite (`repository.py`):** Keeps your enrolled face embeddings, recognition events, and session chat history in one local WAL-mode database (`data/assistant.db`).
