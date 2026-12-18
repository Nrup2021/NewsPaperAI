"""Local sentence-transformer embedding model initialization."""

from functools import lru_cache

from huggingface_hub.errors import OfflineModeIsEnabled
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from requests.exceptions import RequestException

from src.config import settings


class EmbeddingModelError(RuntimeError):
    """Raised when the local embedding model cannot be initialized."""


@lru_cache(maxsize=2)
def get_embedding_model(
    model_name: str = settings.embedding_model_name,
) -> HuggingFaceEmbedding:
    """Initialize a cached local HuggingFace embedding model."""
    try:
        return HuggingFaceEmbedding(model_name=model_name, device="cpu")
    except (
        ImportError,
        OfflineModeIsEnabled,
        OSError,
        RequestException,
        RuntimeError,
        ValueError,
    ) as exc:
        raise EmbeddingModelError(
            f"Could not initialize local embedding model '{model_name}'. "
            "Check the model name, network access for the first download, "
            "and available disk space."
        ) from exc
