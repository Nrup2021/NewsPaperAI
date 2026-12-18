"""Tests for per-session document and conversation lifecycle."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from src.citations import Citation
from src.rag_pipeline import ConversationTurn, RAGResult
from src.session_manager import SessionManager, SessionState, VectorStoreOperations


class FakeStore:
    def __init__(self) -> None:
        self.document_name: str | None = None
        self.reset_count = 0

    def reset(self) -> None:
        self.document_name = None
        self.reset_count += 1

    def index_pdf(self, pdf_path: str | Path) -> bool:
        self.document_name = Path(pdf_path).name
        return True


class FakePipeline:
    def __init__(self, store: VectorStoreOperations) -> None:
        self.store = store

    def answer(
        self, question: str, history: tuple[ConversationTurn, ...] = ()
    ) -> RAGResult:
        assert self.store.document_name is not None
        citation = Citation(
            page_numbers=(1,),
            excerpt=f"Evidence from {self.store.document_name}",
            source_name=self.store.document_name,
        )
        return RAGResult(
            answer=f"Answer from {self.store.document_name}",
            citations=[citation],
            status="answered",
        )


def build_manager() -> tuple[SessionManager, dict[str, FakeStore]]:
    stores: dict[str, FakeStore] = {}

    def get_store(session_id: str) -> FakeStore:
        return stores.setdefault(session_id, FakeStore())

    manager = SessionManager(
        vector_store_factory=get_store,
        pipeline_factory=FakePipeline,
    )
    return manager, stores


def create_upload(directory: Path, name: str) -> Path:
    path = directory / name
    path.write_bytes(b"fake PDF bytes; the fake store does not parse them")
    return path


def test_sessions_have_distinct_ids_and_document_indexes(tmp_path: Path) -> None:
    manager, _ = build_manager()
    first = manager.new_session()
    second = manager.new_session()

    assert first.session_id != second.session_id
    manager.upload_pdf(create_upload(tmp_path, "first.pdf"), first)
    manager.upload_pdf(create_upload(tmp_path, "second.pdf"), second)

    _, first_result = manager.ask("What happened?", first)
    _, second_result = manager.ask("What happened?", second)

    assert first_result.citations[0].source_name == "first.pdf"
    assert second_result.citations[0].source_name == "second.pdf"


def test_replacement_clears_previous_index_and_chat(tmp_path: Path) -> None:
    manager, stores = build_manager()
    state = manager.new_session()
    first_path = create_upload(tmp_path, "first.pdf")
    replacement_path = create_upload(tmp_path, "replacement.pdf")
    manager.upload_pdf(first_path, state)
    state.conversation.append(ConversationTurn("Question", "Old answer"))

    result = manager.upload_pdf(replacement_path, state)
    _, answer = manager.ask("Ask about the new edition", state)

    assert result.success
    assert state.document_name == "replacement.pdf"
    assert state.conversation == [
        ConversationTurn(
            "Ask about the new edition", "Answer from replacement.pdf"
        )
    ]
    assert answer.citations[0].source_name == "replacement.pdf"
    assert stores[state.session_id].reset_count == 2


def test_invalid_replacement_fails_closed_and_clears_old_chat(
    tmp_path: Path,
) -> None:
    manager, stores = build_manager()
    state = manager.new_session()
    manager.upload_pdf(create_upload(tmp_path, "paper.pdf"), state)
    state.conversation.append(ConversationTurn("Old question", "Old answer"))
    invalid = create_upload(tmp_path, "not-a-pdf.txt")

    operation = manager.upload_pdf(invalid, state)
    _, answer = manager.ask("Can I query old content?", state)

    assert not operation.success
    assert state.document_name is None
    assert state.conversation == []
    assert "no_document" == answer.status
    assert stores[state.session_id].document_name is None


def test_questions_are_blocked_until_successful_upload() -> None:
    manager, stores = build_manager()
    state = manager.new_session()

    session, result = manager.ask("Any headlines?", state)

    assert session is state
    assert result.status == "no_document"
    assert not stores


def test_clear_chat_preserves_document_and_reset_clears_index(
    tmp_path: Path,
) -> None:
    manager, stores = build_manager()
    state = manager.new_session()
    manager.upload_pdf(create_upload(tmp_path, "paper.pdf"), state)
    state.conversation.append(ConversationTurn("Question", "Answer"))

    cleared = manager.clear_chat(state)
    assert cleared.document_name == "paper.pdf"
    assert cleared.conversation == []
    assert stores[state.session_id].document_name == "paper.pdf"

    reset = manager.reset_document(state)
    assert reset.success
    assert reset.state.document_name is None
    assert reset.state.conversation == []
    assert stores[state.session_id].document_name is None
    assert "may remain" in reset.message


def test_cleanup_resets_expired_session_index(tmp_path: Path) -> None:
    manager, stores = build_manager()
    state = manager.new_session()
    manager.upload_pdf(create_upload(tmp_path, "paper.pdf"), state)
    state.conversation.append(ConversationTurn("Question", "Answer"))

    manager.cleanup_session(state)

    assert state.document_name is None
    assert state.conversation == []
    assert stores[state.session_id].document_name is None


def test_reset_failure_is_reported_without_logging_error_path(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken_store(session_id: str) -> FakeStore:
        raise OSError("/private/local/chroma/unsafe")

    manager = SessionManager(vector_store_factory=broken_store)
    state = SessionState(document_name="paper.pdf")

    with caplog.at_level(logging.ERROR):
        operation = manager.reset_document(state)

    assert not operation.success
    assert state.document_name is None
    assert state.cleanup_pending
    assert "could not be cleared" in operation.message
    assert "/private/local/chroma/unsafe" not in caplog.text


def test_expiry_retries_a_failed_index_cleanup() -> None:
    class FailingStore(FakeStore):
        def reset(self) -> None:
            raise OSError("transient storage failure")

    calls = 0

    def factory(session_id: str) -> FakeStore:
        nonlocal calls
        calls += 1
        return FailingStore() if calls == 1 else FakeStore()

    manager = SessionManager(vector_store_factory=factory)
    state = SessionState(document_name="paper.pdf")
    first_reset = manager.reset_document(state)

    assert not first_reset.success
    assert state.cleanup_pending

    manager.cleanup_session(state)

    assert not state.cleanup_pending
    assert calls == 2


def test_expired_session_without_document_does_not_create_storage() -> None:
    calls: list[str] = []

    def factory(session_id: str) -> FakeStore:
        calls.append(session_id)
        return FakeStore()

    manager = SessionManager(vector_store_factory=factory)
    state = manager.new_session()

    manager.cleanup_session(state)

    assert calls == []
