from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_prefix="VERIOPS_",
    )
    gemini_api_key: SecretStr | None = Field(
        default=None, validation_alias="GEMINI_API_KEY"
    )
    fast_model: str = "gemini-3.5-flash-lite"
    smart_model: str = "gemini-3.5-flash"
    local_model: str = "qwen2.5:1.5b"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    local_base_url: str = "http://localhost:11434/v1"
    request_timeout_s: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    max_concurrency: int = Field(default=5, ge=1)
    cache_db_path: Path = Path(".veriops_cache.db")


def get_settings() -> Settings:
    return Settings()
