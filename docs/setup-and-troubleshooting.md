# Setup & Troubleshooting

## 1. Environment & Dependencies
This project uses `mise` to pin Python `3.12` and `uv` to manage `.venv` and `uv.lock`:
```powershell
mise install
uv sync
```
On Windows, `uv sync` also installs `nvidia-cublas-cu12`, `nvidia-cudnn-cu12`, and `nvidia-cuda-runtime-cu12` inside `.venv` so `faster-whisper` can use CUDA `float16` without a system-wide CUDA Toolkit installer.

## 2. Kokoro ONNX Voice Models
Local TTS expects these two files inside `models/`:
- `models/kokoro-v1.0.onnx`
- `models/voices-v1.0.bin`

If either file is missing, `SpeechSpeaker` automatically falls back to `edge-tts`.

## 3. Common Issues

### `ModuleNotFoundError: No module named 'ai_assistant'`
- **Cause:** Running `main.py` with the global system Python instead of `.venv`.
- **Fix:** Always run via `uv run python src/ai_assistant/main.py` (or `.\.venv\Scripts\python.exe src\ai_assistant\main.py`). `.vscode/settings.json` is also configured to point VS Code to `.venv\Scripts\python.exe`.

### `cublas64_12.dll is not found`
- **Cause:** Missing CUDA 12 runtime DLLs on `PATH`.
- **Fix:** Run `uv sync` so the `nvidia-*-cu12` wheels are installed in `.venv`; `device.py` registers `nvidia/*/bin` automatically at startup, and `listener.py` hot-swaps to `cpu / int8` if CUDA still fails.

### Camera Not Opening or Wrong Resolution
- Adjust `CAMERA_INDEX` (`0`, `1`, ...) in `.env`. On Windows, `CameraStream` uses `cv2.CAP_DSHOW` for fast `1280x720 @ 30fps` startup.
