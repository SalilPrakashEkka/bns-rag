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

    # NVIDIA (build.nvidia.com). The key is optional so DB-only work runs without it.
    # Model IDs change and get retired (the v1 reranker was retired 2026-11-16):
    # check each model's page before changing these. Verified working 2026-11-30.
    nvidia_api_key: SecretStr | None = None
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    embed_model: str = "nvidia/nemotron-3.5-embed-1b"
    embed_dim: int = 2048  # must match halfvec(...) in sql/migrations/001_chunks.sql
    embed_batch: int = 32
    rerank_model: str = "nvidia/nemotron-3.5-rerank-8b"
    rerank_url: str = (
        "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking"
    )
    llm_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"

    # Retrieval (tuned on eval/golden_set.jsonl, dev split only)
    candidates: int = 20  # results each search returns before fusion
    top_k: int = 5  # sections given to the LLM
    # k=5 and keyword weight 0.25 tied vector-only hit@5 on dev; the paper's k=60
    # let mid-ranked "in both lists" results push out vector's rank-1 hit.
    rrf_k: int = 5
    rrf_weight_vector: float = 1.0
    rrf_weight_keyword: float = 0.25
    # Reranker logit below which we refuse without calling the LLM. On dev, in-scope
    # min was -2.77 and out-of-scope max -2.82: too close to cut tightly, so this sits
    # below both and the prompt's NOT_FOUND rule is the second refusal layer.
    refuse_below: float = -3.0

    # API: when set, every request must send it in the X-API-Key header
    api_key: SecretStr | None = None
    api_url: str = "http://localhost:8030"  # where the Streamlit UI finds the API


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
