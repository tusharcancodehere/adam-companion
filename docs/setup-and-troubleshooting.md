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

## Configuration (`.env` & `src/ai_assistant/config.py`)

Copy `.env.example` to `.env` to get started. Common `.env` variables:
- `GEMINI_API_KEYS` — comma-separated Gemini API keys for automatic rotation.
- `GEMINI_MODEL_CHAIN` — comma-separated fallback chain (default: `gemini-3.8-flash,gemini-3.6-flash,gemini-4-hydrogen,gemini-3.5-flash-lite`).
- `DEVICE_PREFERENCE` — `auto` (default, CUDA 12 with CPU fallback), `cuda`, or `cpu`.
- `FULLSCREEN_UI` / `EYE_COLOR_HEX` — toggle full-screen (`true`/`false`) and eye color (`#38E8FF`).
- `CAMERA_INDEX` — change `0` to `1` if you have multiple webcams or a virtual camera.
- `WHISPER_MODEL` / `VAD_THRESHOLD` / `SILENCE_CHUNKS_TO_END` — speech recognition (`small.en`) and end-of-utterance silence timing (`16` chunks = `~512 ms`).
- `TTS_ENGINE` / `TTS_VOICE` — TTS engine (`kokoro` or `edge`) and voice name.
- `ENABLE_AUDIO_FX` / `ENABLE_VOICE_BARGE_IN` / `BARGE_IN_RMS_THRESHOLD` — synthesized chimes and echo-safe voice barge-in threshold.
- `ALLOW_CAMERA_VISION` — enable/disable the on-demand `look_at_camera` multimodal tool.

### Customizing Allowed OS Actions
Open [config.py](../src/ai_assistant/config.py) to enable/disable OS actions (`enable_os_actions`, `allow_open_urls`, `allow_open_apps`, `allow_timers`, `allow_web_search`, `allow_camera_vision`) or add/remove desktop apps in `allowed_apps`.

---

## Quick Fixes

### "No module named 'ai_assistant'"
- **Why:** Your editor ran the global Python instead of the project's `.venv`.
- **Fix:** Run with `uv run python src/ai_assistant/main.py` (or `.\.venv\Scripts\python.exe src\ai_assistant\main.py`).

### CUDA / `onnxruntime_providers_cuda.dll` or `cublas64_12.dll` errors
- **Why:** `onnxruntime-gpu` (`1.19–1.20.x`) requires the CUDA 12 runtime wheels (`nvidia-cublas-cu12`, `nvidia-cuda-runtime-cu12`, `nvidia-cudnn-cu12`, `nvidia-cufft-cu12`) and an `onnxruntime` override so CPU `onnxruntime` doesn't shadow GPU.
- **Fix:** Run `uv sync` and verify with:
  ```powershell
  .\.venv\Scripts\python.exe -m ai_assistant.device
  ```
  You should see `device='cuda'` and `onnx_providers=['CUDAExecutionProvider', 'CPUExecutionProvider']`. Even if CUDA fails mid-chat, `SpeechListener` automatically switches Whisper to CPU `int8`.

### Camera won't open
- **Fix:** If you have more than one webcam (or a virtual camera), change `CAMERA_INDEX=0` to `1` in your `.env` file.

### Running Tests & Lint
```powershell
.\.venv\Scripts\ruff.exe format --check .
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe -m pytest -v
```
