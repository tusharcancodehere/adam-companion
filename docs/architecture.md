# How Adam Works

Instead of doing one thing at a time (which would make the eyes freeze while he thinks or talks), Adam runs three independent loops side by side:

```mermaid
flowchart LR
    Cam["Webcam (720p)"] --> Eyes["Face Match + RoboEyes Screen"]
    Eyes --> DB["SQLite Memory"]

    Mic["Microphone"] --> Listen["Speech to Text (Local)"]
    Listen --> Brain["Gemini Router (With Backups)"]
    Brain <--> DB
    Brain --> Speak["Voice Output (Local)"]
    Speak -. "Mutes mic while talking" .-> Mic
```

## The 4 Parts in Plain English

### 1. Eyes & Face Memory (`src/ai_assistant/vision/`)
- **Camera (`camera.py`):** Grabs fresh `720p` frames in the background so the screen stays smooth.
- **Face Match (`recognizer.py`):** Recognizes *who* you are locally and locks onto the first person he sees. If you step away briefly, he waits a moment before resetting so blinking or turning your head doesn't break the lock.
- **RoboEyes (`robo_eyes.py`):** Draws Adam's full-screen eyes—blinking naturally, following your movement, looking around when nobody is there, and showing a thinking animation while waiting for a reply.

### 2. Ears & Voice (`src/ai_assistant/audio/`)
- **Ears (`listener.py`):** Waits quietly until it hears a real human voice (ignoring room noise), then turns your speech into text locally. While Adam is speaking, his mic mutes automatically so he never talks to himself.
- **Voice (`speaker.py`):** Speaks each sentence as soon as it's ready instead of waiting for a whole paragraph. Uses `kokoro-onnx` locally by default, or `edge-tts` if local voice files aren't present.

### 3. Thinking & Backup Keys (`src/ai_assistant/llm/`)
- **Router (`router.py`):** Sends your question to Gemini. If one API key hits its limit, it quietly switches to your next key or steps down to a faster backup model—no crash, no interruption.
- **Personality (`prompts.py`):** Reminds Adam to speak like a friendly human (short, natural sentences with no markdown symbols).

### 4. Local Memory (`src/ai_assistant/db/`)
- **SQLite (`repository.py`):** Keeps your enrolled face data and recent chat history in one local file (`data/assistant.db`) so Adam remembers the flow of your conversation.
