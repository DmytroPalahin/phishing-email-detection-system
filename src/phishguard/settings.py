"""Runtime configuration (12-factor): environment variables prefixed ``PHISHGUARD_``.

Example:
    ``PHISHGUARD_MODEL_DIR=/models/champion PHISHGUARD_API_KEY=... phishguard serve``
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Service settings. Every field can be set via ``PHISHGUARD_<NAME>``."""

    model_config = SettingsConfigDict(env_prefix="PHISHGUARD_", env_file=".env", extra="ignore")

    model_dir: Path = Path("models/champion")
    model_sha256: str | None = Field(
        default=None, description="Pin the expected artifact digest (supply-chain protection)."
    )
    index_dir: Path | None = Path("models/index")
    similar_k: int = Field(default=5, ge=0, le=50)

    api_key: SecretStr | None = Field(default=None, description="Require X-API-Key when set.")
    max_request_bytes: int = 5 * 1024 * 1024
    max_batch_size: int = 100
    cors_origins: list[str] = Field(default_factory=list)

    stt_enabled: bool = False
    stt_model: str = Field(default="base", description="faster-whisper model size or path.")
    stt_device: str = "auto"
    stt_compute_type: str = "int8"

    log_level: str = "INFO"
    log_json: bool = False


@lru_cache
def get_settings() -> Settings:
    """Process-wide settings singleton."""
    return Settings()
