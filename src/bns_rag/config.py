"""Settings, read once from environment variables and the .env file.

Import `settings` anywhere; never read os.environ directly elsewhere.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]  # repo root (src/bns_rag/config.py -> ../..)
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # Database
    database_url: str = "postgresql://bns:bns@localhost:5432/bns_rag"
    db_pool_min: int = Field(1, ge=0)
    db_pool_max: int = Field(10, ge=1)
    db_pool_timeout: float = 10.0  # seconds to wait for a free connection

    # NVIDIA (build.nvidia.com). Optional here so DB-only work runs without a key.
    nvidia_api_key: SecretStr | None = None
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    embed_model: str | None = None
    rerank_model: str | None = None
    llm_model: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
