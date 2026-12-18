"""Application configuration loaded from environment variables."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _positive_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return parsed


def _nonnegative_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a non-negative integer.") from exc
    if parsed < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return parsed


def _positive_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive number.") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive number.")
    return parsed


@dataclass(frozen=True)
class Settings:
    max_upload_size_mb: int = 50
    max_pdf_pages: int = 500
    chunk_size: int = 512
    chunk_overlap: int = 80
    retrieval_top_k: int = 6
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_persist_dir: Path = Path("data/chroma")
    ollama_model_name: str = "qwen2.5:3b"
    ollama_base_url: str = "http://localhost:11434"
    ollama_request_timeout: float = 120.0

    @classmethod
    def from_env(cls) -> "Settings":
        settings = cls(
            max_upload_size_mb=_positive_int(
                "NEWSPAPER_AI_MAX_UPLOAD_SIZE_MB", 50
            ),
            max_pdf_pages=_positive_int("NEWSPAPER_AI_MAX_PDF_PAGES", 500),
            chunk_size=_positive_int("NEWSPAPER_AI_CHUNK_SIZE", 512),
            chunk_overlap=_nonnegative_int("NEWSPAPER_AI_CHUNK_OVERLAP", 80),
            retrieval_top_k=_positive_int("NEWSPAPER_AI_RETRIEVAL_TOP_K", 6),
            embedding_model_name=os.getenv(
                "NEWSPAPER_AI_EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            ),
            chroma_persist_dir=Path(
                os.getenv("NEWSPAPER_AI_CHROMA_DIR", "data/chroma")
            ),
            ollama_model_name=os.getenv(
                "NEWSPAPER_AI_OLLAMA_MODEL", "qwen2.5:3b"
            ),
            ollama_base_url=os.getenv(
                "NEWSPAPER_AI_OLLAMA_BASE_URL", "http://localhost:11434"
            ),
            ollama_request_timeout=_positive_float(
                "NEWSPAPER_AI_OLLAMA_TIMEOUT_SECONDS", 120.0
            ),
        )
        if settings.chunk_overlap >= settings.chunk_size:
            raise ValueError(
                "NEWSPAPER_AI_CHUNK_OVERLAP must be smaller than chunk size."
            )
        if not settings.embedding_model_name.strip():
            raise ValueError("NEWSPAPER_AI_EMBEDDING_MODEL cannot be empty.")
        if not settings.ollama_model_name.strip():
            raise ValueError("NEWSPAPER_AI_OLLAMA_MODEL cannot be empty.")
        if not settings.ollama_base_url.strip():
            raise ValueError("NEWSPAPER_AI_OLLAMA_BASE_URL cannot be empty.")
        return settings


settings = Settings.from_env()
