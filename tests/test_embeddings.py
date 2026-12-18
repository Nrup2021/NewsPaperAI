"""Tests for local embedding model initialization."""

import pytest

from src import embeddings
from src.embeddings import EmbeddingModelError


def test_embedding_factory_uses_configured_local_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str]] = []
    model_instance = object()

    def fake_embedding(model_name: str, device: str) -> object:
        calls.append((model_name, device))
        return model_instance

    monkeypatch.setattr(embeddings, "HuggingFaceEmbedding", fake_embedding)
    embeddings.get_embedding_model.cache_clear()

    model = embeddings.get_embedding_model("local/test-model")

    assert model is model_instance
    assert calls == [("local/test-model", "cpu")]
    embeddings.get_embedding_model.cache_clear()


def test_embedding_download_errors_are_explained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_initialization(model_name: str, device: str) -> object:
        raise OSError("download failed")

    monkeypatch.setattr(embeddings, "HuggingFaceEmbedding", fail_initialization)
    embeddings.get_embedding_model.cache_clear()

    with pytest.raises(EmbeddingModelError, match="network access"):
        embeddings.get_embedding_model("local/test-model")
    embeddings.get_embedding_model.cache_clear()
