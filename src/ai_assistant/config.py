# Application configuration loaded from environment variables and .env
import os
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Silence noisy Windows symlink warnings from huggingface_hub
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Identity & UI
    assistant_name: str = "Adam"
    fullscreen_ui: bool = True
    eye_color_hex: str = "#38E8FF"

    # Gemini API keys and fallback model chain (comma-separated in .env)
    gemini_api_keys: str = ""
    gemini_model_chain: str = (
        "gemini-3.8-flash,gemini-3.6-flash,gemini-4-hydrogen,gemini-3.5-flash-lite"
    )

    # Hardware preference: auto picks CUDA if available and falls back to CPU
    device_preference: Literal["auto", "cuda", "cpu"] = "auto"

    # Default camera configuration: 720p @ 30fps
    camera_index: int = 0
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30

    # Face recognition thresholds & hysteresis
    face_similarity_threshold: float = 0.55
    face_margin_threshold: float = 0.08
    face_lock_frames: int = 5
    face_unlock_frames: int = 15

    # Audio & speech settings
    whisper_model: str = "small.en"
    vad_threshold: float = 0.5
    silence_chunks_to_end: int = 16  # 16 * 32ms = ~512ms silence ends an utterance
    tts_engine: Literal["kokoro", "edge"] = "kokoro"
    tts_voice: str = "am_michael"
    edge_tts_voice: str = "en-US-AndrewMultilingualNeural"
    enable_audio_fx: bool = True
    enable_voice_barge_in: bool = True
    barge_in_rms_threshold: float = 0.08

    # SQLite database path
    db_path: Path = Path("data/assistant.db")

    # Jarvis OS Action Permissions (edit directly here or override via .env)
    enable_os_actions: bool = True
    allow_open_urls: bool = True
    allow_open_apps: bool = True
    allow_timers: bool = True
    allow_web_search: bool = True
    allow_camera_vision: bool = True

    # Add or remove applications Adam is allowed to launch ("spoken name": "executable/target")
    allowed_apps: dict[str, str] = Field(
        default_factory=lambda: {
            "notepad": "notepad.exe",
            "calculator": "calc.exe",
            "explorer": "explorer.exe",
            "terminal": "wt.exe",
            "chrome": "chrome.exe",
            "edge": "msedge.exe",
            "vscode": "code",
        }
    )

    @property
    def api_keys_list(self) -> list[str]:
        return [k.strip() for k in self.gemini_api_keys.split(",") if k.strip()]

    @property
    def model_chain_list(self) -> list[str]:
        return [m.strip() for m in self.gemini_model_chain.split(",") if m.strip()]

    @property
    def eye_color_bgr(self) -> tuple[int, int, int]:
        # Convert #RRGGBB hex string to OpenCV BGR tuple
        h = self.eye_color_hex.strip().lstrip("#")
        if len(h) != 6:
            return (255, 232, 56)
        try:
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        except ValueError:
            return (255, 232, 56)
        return (b, g, r)


if __name__ == "__main__":
    cfg = Settings()
    print(
        f"config.py self-test: name={cfg.assistant_name}, "
        f"eye_bgr={cfg.eye_color_bgr}, cam={cfg.camera_width}x{cfg.camera_height}@{cfg.camera_fps}"
    )
