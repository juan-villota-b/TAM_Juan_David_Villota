"""Configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "si", "sí", "on"}


@dataclass
class Config:
    """Runtime settings. Every field can be overridden with an environment variable."""

    ollama_url: str = "http://127.0.0.1:11434"
    chat_provider: str = "ollama"
    embed_provider: str = "ollama"
    chat_model: str = "qwen3:0.6b"
    opencode_base_url: str = "https://opencode.ai/inference/go/openai/v1"
    opencode_api_key: str = ""
    embed_model: str = "qwen3-embedding:0.6b"
    data_dir: Path = field(default_factory=lambda: Path("data"))
    database_url: str = ""

    top_k: int = 6
    min_score: float = 0.25
    history_min_score: float = 0.45

    chunk_size: int = 1000
    chunk_overlap: int = 150
    embed_batch: int = 16
    max_context_chars: int = 10000

    max_pdf_mb: int = 25
    max_docs: int = 10
    max_pages: int = 400
    session_ttl_hours: int = 48
    session_sweep_seconds: int = 3600
    doc_router: bool = True
    local_control_url: str = ""
    local_control_token: str = ""
    local_lease_seconds: int = 180
    circuits_session: str = ""
    circuits_embedding: str = "opencode-go/text-embedding-3-small"

    num_ctx: int = 8192
    num_predict: int = 2048
    temperature: float = 0.1

    @classmethod
    def from_env(cls) -> "Config":
        cfg = cls(
            ollama_url=_env_str("OLLAMA_URL", cls.ollama_url).rstrip("/"),
            chat_provider=_env_str("RAG_CHAT_PROVIDER", cls.chat_provider),
            embed_provider=_env_str("RAG_EMBED_PROVIDER", cls.embed_provider),
            chat_model=_env_str("RAG_CHAT_MODEL", cls.chat_model),
            opencode_base_url=_env_str("OPENCODE_BASE_URL", cls.opencode_base_url).rstrip("/"),
            opencode_api_key=_env_str("OPENCODE_API_KEY", cls.opencode_api_key),
            embed_model=_env_str("RAG_EMBED_MODEL", cls.embed_model),
            data_dir=Path(_env_str("RAG_DATA_DIR", "data")),
            database_url=_env_str("RAG_DATABASE_URL", cls.database_url),
            top_k=_env_int("RAG_TOP_K", cls.top_k),
            min_score=_env_float("RAG_MIN_SCORE", cls.min_score),
            history_min_score=_env_float(
                "RAG_HISTORY_MIN_SCORE", cls.history_min_score
            ),
            chunk_size=_env_int("RAG_CHUNK_SIZE", cls.chunk_size),
            chunk_overlap=_env_int("RAG_CHUNK_OVERLAP", cls.chunk_overlap),
            embed_batch=_env_int("RAG_EMBED_BATCH", cls.embed_batch),
            max_context_chars=_env_int("RAG_MAX_CONTEXT_CHARS", cls.max_context_chars),
            max_pdf_mb=_env_int("RAG_MAX_PDF_MB", cls.max_pdf_mb),
            max_docs=_env_int("RAG_MAX_DOCS", cls.max_docs),
            max_pages=_env_int("RAG_MAX_PAGES", cls.max_pages),
            session_ttl_hours=_env_int("RAG_SESSION_TTL_HOURS", cls.session_ttl_hours),
            session_sweep_seconds=_env_int(
                "RAG_SESSION_SWEEP_SECONDS", cls.session_sweep_seconds
            ),
            doc_router=_env_bool("RAG_DOC_ROUTER", cls.doc_router),
            local_control_url=_env_str(
                "RAG_LOCAL_CONTROL_URL", cls.local_control_url
            ).rstrip("/"),
            local_control_token=_env_str(
                "RAG_LOCAL_CONTROL_TOKEN", cls.local_control_token
            ),
            local_lease_seconds=_env_int(
                "RAG_LOCAL_LEASE_SECONDS", cls.local_lease_seconds
            ),
            circuits_session=_env_str(
                "RAG_CIRCUITS_SESSION", cls.circuits_session
            ),
            circuits_embedding=_env_str(
                "RAG_CIRCUITS_EMBEDDING", cls.circuits_embedding
            ),
            num_ctx=_env_int("RAG_NUM_CTX", cls.num_ctx),
            num_predict=_env_int("RAG_NUM_PREDICT", cls.num_predict),
            temperature=_env_float("RAG_TEMPERATURE", cls.temperature),
        )
        if cfg.chat_provider not in {"ollama", "opencode", "opencode-go"}:
            cfg.chat_provider = "ollama"
        if cfg.embed_provider not in {"ollama", "opencode", "opencode-go"}:
            cfg.embed_provider = "ollama"
        cfg.top_k = max(1, min(cfg.top_k, 12))
        cfg.embed_batch = max(1, min(cfg.embed_batch, 32))
        cfg.chunk_size = max(200, cfg.chunk_size)
        cfg.chunk_overlap = max(0, min(cfg.chunk_overlap, cfg.chunk_size // 2))
        cfg.local_lease_seconds = max(30, cfg.local_lease_seconds)
        cfg.session_sweep_seconds = max(60, cfg.session_sweep_seconds)
        return cfg
