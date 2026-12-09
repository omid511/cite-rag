"""Runtime configuration for CiteRAG."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


class Settings(BaseModel):
    """Application settings loaded from environment variables with zero-secret defaults."""

    db_path: Path = Field(
        default_factory=lambda: Path(os.getenv("CITERAG_DB_PATH", str(PROJECT_ROOT / "data" / "cite_rag.db")))
    )
    corpus_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("CITERAG_CORPUS_DIR", str(PROJECT_ROOT / "data" / "corpus")))
    )
    eval_results_path: Path = Field(
        default_factory=lambda: Path(
            os.getenv("CITERAG_EVAL_RESULTS_PATH", str(PROJECT_ROOT / "eval" / "results.json"))
        )
    )
    chunking_strategy: Literal["structure_aware", "fixed_window"] = Field(
        default="structure_aware"
    )
    embedding_dim: int = Field(default_factory=lambda: _env_int("CITERAG_EMBEDDING_DIM", 384))
    chunk_max_words: int = Field(default_factory=lambda: _env_int("CITERAG_CHUNK_MAX_WORDS", 140))
    chunk_overlap_words: int = Field(
        default_factory=lambda: _env_int("CITERAG_CHUNK_OVERLAP_WORDS", 25)
    )
    rrf_k: int = Field(default_factory=lambda: _env_int("CITERAG_RRF_K", 60))
    default_top_k: int = Field(default_factory=lambda: _env_int("CITERAG_DEFAULT_TOP_K", 5))
    min_confidence: float = Field(default_factory=lambda: _env_float("CITERAG_MIN_CONFIDENCE", 0.36))
    min_lexical_coverage: float = Field(
        default_factory=lambda: _env_float("CITERAG_MIN_LEXICAL_COVERAGE", 0.25)
    )
    auto_ingest: bool = Field(default_factory=lambda: _env_bool("CITERAG_AUTO_INGEST", True))

    # Optional OpenAI-compatible embedding endpoint (disabled unless API key is set)
    openai_embed_api_key: str | None = Field(
        default_factory=lambda: os.getenv("CITERAG_EMBED_API_KEY") or None
    )
    openai_embed_base_url: str = Field(
        default_factory=lambda: os.getenv("CITERAG_EMBED_BASE_URL", "https://api.openai.com/v1")
    )
    openai_embed_model: str = Field(
        default_factory=lambda: os.getenv("CITERAG_EMBED_MODEL", "text-embedding-3-small")
    )

    # Optional OpenAI-compatible LLM generation endpoint (disabled unless API key is set)
    openai_llm_api_key: str | None = Field(
        default_factory=lambda: os.getenv("CITERAG_LLM_API_KEY") or None
    )
    openai_llm_base_url: str = Field(
        default_factory=lambda: os.getenv("CITERAG_LLM_BASE_URL", "https://api.openai.com/v1")
    )
    openai_llm_model: str = Field(
        default_factory=lambda: os.getenv("CITERAG_LLM_MODEL", "gpt-4o-mini")
    )
    openai_timeout_seconds: float = Field(
        default_factory=lambda: _env_float("CITERAG_OPENAI_TIMEOUT", 20.0)
    )

    @property
    def embedder_mode(self) -> str:
        return "openai-compatible" if self.openai_embed_api_key else "local-tfidf-svd-hashed"

    @property
    def generator_mode(self) -> str:
        return "openai-compatible" if self.openai_llm_api_key else "deterministic-grounded"


def get_settings() -> Settings:
    """Create a fresh Settings instance from the current environment."""
    return Settings()
