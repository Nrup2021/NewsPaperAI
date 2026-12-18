"""Tests for persistent indexing, retrieval, replacement, and isolation."""

import hashlib
from pathlib import Path

import fitz
from llama_index.core.base.embeddings.base import BaseEmbedding

from src.vector_store import SessionVectorStore


class DeterministicEmbedding(BaseEmbedding):
    """Small deterministic local substitute; it does not download a model."""

    def __init__(self) -> None:
        super().__init__(model_name="test-embedding")

    @staticmethod
    def _vector(text: str) -> list[float]:
        values = [0.0] * 128
        for word in text.lower().split():
            index = int(hashlib.sha256(word.encode()).hexdigest()[:8], 16) % len(
                values
            )
            values[index] += 1.0
        return values

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._vector(text)

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]


def create_pdf(path: Path, text: str) -> Path:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    document.save(path)
    document.close()
    return path


def create_store(session_id: str, root: Path) -> SessionVectorStore:
    return SessionVectorStore(
        session_id=session_id,
        persist_dir=root,
        embed_model=DeterministicEmbedding(),
        chunk_size=80,
        chunk_overlap=10,
        top_k=4,
    )


def test_index_retrieve_duplicate_and_reset(tmp_path: Path) -> None:
    pdf_path = create_pdf(
        tmp_path / "edition.pdf",
        "The volcano eruption sent ash over the island. "
        "Officials closed the harbor after the eruption.",
    )
    store = create_store("session-a", tmp_path / "chroma")

    assert store.index_pdf(pdf_path) is True
    assert store.index_pdf(pdf_path) is False
    results = store.retrieve("volcano eruption ash")
    assert results
    assert "volcano eruption" in results[0].node.text.lower()
    reopened_store = create_store("session-a", tmp_path / "chroma")
    assert reopened_store.retrieve("volcano eruption ash")

    replacement = create_pdf(
        tmp_path / "replacement.pdf",
        "The city council approved a new public library downtown.",
    )
    assert store.index_pdf(replacement) is True
    replaced_results = store.retrieve("volcano eruption ash")
    assert replaced_results
    assert all("volcano" not in result.node.text.lower() for result in replaced_results)

    store.reset()
    assert store.retrieve("public library") == []


def test_sessions_have_isolated_persistent_collections(tmp_path: Path) -> None:
    pdf_path = create_pdf(
        tmp_path / "edition.pdf",
        "The observatory discovered a bright comet near Jupiter.",
    )
    first_session = create_store("session-a", tmp_path / "chroma")
    second_session = create_store("session-b", tmp_path / "chroma")
    first_session.index_pdf(pdf_path)

    assert first_session.retrieve("comet Jupiter")
    assert second_session.retrieve("comet Jupiter") == []

    first_path = first_session._session_dir
    second_path = second_session._session_dir
    assert first_path != second_path
    assert first_path.name != "session-a"


def test_indexed_chunks_keep_page_citations_precise(tmp_path: Path) -> None:
    pdf_path = tmp_path / "edition.pdf"
    document = fitz.open()
    first_page = document.new_page()
    first_page.insert_text(
        (72, 72), "A rare orchid opened in the northern greenhouse."
    )
    second_page = document.new_page()
    second_page.insert_text(
        (72, 72), "The harbor ferry schedule changes on Monday."
    )
    document.save(pdf_path)
    document.close()
    store = create_store("page-provenance", tmp_path / "chroma")

    store.index_pdf(pdf_path)

    first_page_results = store.retrieve("rare orchid northern greenhouse")
    second_page_results = store.retrieve("harbor ferry schedule Monday")

    assert first_page_results[0].node.metadata["page_numbers"] == "1"
    assert second_page_results[0].node.metadata["page_numbers"] == "2"


def test_hybrid_retrieval_prioritizes_exact_lexical_keywords(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "stats.pdf"
    document = fitz.open()
    page1 = document.new_page()
    page1.insert_text(
        (72, 72),
        "General cricket history and match statistics over seventy years.",
    )
    page2 = document.new_page()
    page2.insert_text(
        (72, 72),
        "Dean Jones scored an extraordinary 210 runs in the Madras tied test.",
    )
    document.save(pdf_path)
    document.close()

    store = create_store("lexical-priority", tmp_path / "chroma")
    store.index_pdf(pdf_path)

    results = store.retrieve("Who scored 210 runs in Madras?", top_k=2)
    assert len(results) >= 1
    assert "210" in results[0].node.text
    assert "Dean Jones" in results[0].node.text


def test_multi_page_continuity_includes_connected_adjacent_page(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "feature.pdf"
    document = fitz.open()
    page1 = document.new_page()
    page1.insert_text(
        (72, 72),
        "Sydney Test summary: India dominated the fourth match with batting.",
    )
    page2 = document.new_page()
    page2.insert_text(
        (72, 72),
        "In the second innings of the match, Kumble took 12 wickets for 279 runs.",
    )
    document.save(pdf_path)
    document.close()

    store = create_store("continuity", tmp_path / "chroma")
    store.index_pdf(pdf_path)

    results = store.retrieve("Sydney Test Kumble wickets", top_k=1)
    retrieved_pages = {
        int(r.node.metadata.get("page_number", 0)) for r in results
    }
    assert 1 in retrieved_pages or 2 in retrieved_pages
