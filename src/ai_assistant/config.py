"""Application configuration loaded from environment variables and .env."""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized runtime settings with sensible defaults for local execution."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Gemini API keys and fallback model chain (comma-separated in .env)
    gemini_api_keys: str = ""
    gemini_model_chain: str = "gemini-2.5-flash,gemini-2.5-flash-lite"

    # Hardware preference: auto picks CUDA if available and falls back to CPU
    device_preference: Literal["auto", "cuda", "cpu"] = "auto"

    # Default camera configuration: 720p @ 30fps
    camera_index: int = 0
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30

    # Face recognition thresholds & smoothing
    face_similarity_threshold: float = 0.55
    face_margin_threshold: float = 0.08
    face_lock_frames: int = 5
    face_unlock_frames: int = 15

    # Audio & speech settings
    whisper_model: str = "small.en"
    tts_engine: Literal["kokoro", "edge"] = "kokoro"
    tts_voice: str = "am_michael"
    edge_tts_voice: str = "en-US-AndrewMultilingualNeural"

    # SQLite database location
    db_path: Path = Path("data/assistant.db")

    @property
    def api_keys_list(self) -> list[str]:
        """Return non-empty Gemini API keys in priority order."""
        return [k.strip() for k in self.gemini_api_keys.split(",") if k.strip()]

    @property
    def model_chain_list(self) -> list[str]:
        """Return ordered Gemini model names for automatic fallback."""
        return [m.strip() for m in self.gemini_model_chain.split(",") if m.strip()]


if __name__ == "__main__":
    cfg = Settings()
    print("Loaded Settings:")
    print(f"  device_preference={cfg.device_preference}")
    print(f"  camera={cfg.camera_width}x{cfg.camera_height}@{cfg.camera_fps}fps")
    print(f"  model_chain={cfg.model_chain_list}")
    print(f"  api_keys_configured={len(cfg.api_keys_list)}")
    print(f"  db_path={cfg.db_path}")
