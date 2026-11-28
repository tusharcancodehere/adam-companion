# Setup & Common Fixes

## First-Time Setup
Run these two commands in the project folder:
```powershell
mise install
uv sync
```
This sets up Python `3.12` and installs everything inside `.venv`—including the NVIDIA GPU libraries for fast local speech recognition. If a machine doesn't have an NVIDIA GPU, Adam automatically runs on the CPU instead.

## Voice Files (`models/`)
For offline, human-sounding speech, Adam looks for two files in `models/`:
- `models/kokoro-v1.0.onnx`
- `models/voices-v1.0.bin`

If they aren't there, he automatically falls back to `edge-tts` (which uses an internet connection).

---

## Quick Fixes

### "No module named 'ai_assistant'"
- **Why:** Your editor ran the global Python instead of the project's `.venv`.
- **Fix:** Run with `uv run python src/ai_assistant/main.py` (or select `.venv\Scripts\python.exe` in VS Code).

### Stopped listening or "cublas64_12.dll not found"
- **Why:** The GPU speech engine couldn't find its CUDA 12 libraries.
- **Fix:** Run `uv sync` to pull the bundled CUDA libraries into `.venv`. Even if CUDA fails mid-chat, Adam now automatically switches speech recognition to CPU so he keeps listening.

### Camera won't open
- **Fix:** If you have more than one webcam (or a virtual camera), change `CAMERA_INDEX=0` to `1` in your `.env` file.
