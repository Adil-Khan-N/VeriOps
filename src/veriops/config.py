from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import SecretStr, Field
from pathlib import Path


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file = ".env",
        env_file_encoding = "utf-8",
        extra = "ignore"
    )
    gemini_api_key : SecretStr | None = None
    fast_model: str = "gemini-2.5-flash-lite"
    smart_model: str = "gemini-2.5-flash"
    local_model: str = "qwen2.5:1.5b"

    local_base_url: str = "http://localhost:11434/v1"
    request_timeout_s: float = Field(default = 30.0, gt = 0)
    max_retries: int = 3 
    max_concurrency: int = 5 
    cache_db_path: Path = Path(".veriops_cache.db")

def getSettings()->Settings:
    return Settings()