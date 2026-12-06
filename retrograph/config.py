"""Application configuration.

The project runs in two modes:

* ``demo`` – no LLM key is configured.  A deterministic planner/responder built on
  the exact same LangGraph + LangChain tool pipeline is used, so the whole product
  is runnable offline.
* ``llm`` – an OpenAI-compatible chat model (DeepSeek, Qwen, OpenAI, Ollama, ...)
  is configured.  The same graph uses the model for planning and grounded answer
  synthesis.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "RetroGraph"
    app_env: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    debug: bool = False

    database_path: str = str(BASE_DIR / "data" / "retrograph.db")
    knowledge_dir: str = str(BASE_DIR / "retrograph" / "data" / "knowledge")
    demo_customer_id: str = "u_1001"

    # ------------------------------------------------------------------ LLM
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.2
    llm_timeout: int = 60
    llm_max_tokens: int = 1200
    enable_llm_planner: bool = True

    # ------------------------------------------------------------ Embeddings
    # local | bge_m3 | openai
    embedding_provider: str = "local"
    embedding_dim: int = 768
    embedding_model: str = "BAAI/bge-m3"
    embedding_api_url: str = ""
    embedding_api_key: str = ""

    # ---------------------------------------------------------------- Milvus
    # Empty => in-process vector index.  Set to http://localhost:19530 to use
    # the optional Milvus docker-compose profile.
    milvus_uri: str = ""
    milvus_collection: str = "retrograph_knowledge"
    milvus_token: str = ""

    # ------------------------------------------------------------- Retrieval
    retrieval_top_k: int = 5
    retrieval_candidate_k: int = 24
    rrf_k: int = 60
    dense_weight: float = 0.55
    sparse_weight: float = 0.45
    max_supplement_rounds: int = 2
    max_tool_calls: int = 8

    # ---------------------------------------------------------------- Server
    cors_origins: str = "*"
    session_history_limit: int = 12

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key.strip())

    @property
    def mode(self) -> str:
        return "llm" if self.llm_enabled else "demo"

    @property
    def mode_label(self) -> str:
        if self.llm_enabled:
            return f"LLM · {self.llm_model}"
        return "Demo Agent · 离线可运行"

    @property
    def knowledge_path(self) -> Path:
        return Path(self.knowledge_dir)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
