"""Stateless operations over per-browser-session newspaper state."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from src.pdf_processor import PathLike, PDFProcessingError
from src.rag_pipeline import ConversationTurn, RAGPipeline, RAGResult
from src.vector_store import SessionVectorStore

logger = logging.getLogger(__name__)


class VectorStoreOperations(Protocol):
    def reset(self) -> None: ...

    def index_pdf(self, pdf_path: PathLike) -> bool: ...


class PipelineOperations(Protocol):
    def answer(
        self, question: str, history: tuple[ConversationTurn, ...]
    ) -> RAGResult: ...


@dataclass
class SessionState:
    """Data stored by Gradio for one browser session."""

    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    document_name: str | None = None
    conversation: list[ConversationTurn] = field(default_factory=list)
    cleanup_pending: bool = False


@dataclass(frozen=True)
class SessionOperation:
    state: SessionState
    message: str
    success: bool


def _default_vector_store_factory(session_id: str) -> SessionVectorStore:
    return SessionVectorStore(session_id)


class SessionManager:
    """Manage a session's document and chat without retaining user state."""

    def __init__(
        self,
        vector_store_factory: Callable[[str], VectorStoreOperations] = (
            _default_vector_store_factory
        ),
        pipeline_factory: Callable[[VectorStoreOperations], PipelineOperations] = (
            RAGPipeline
        ),
    ) -> None:
        self._vector_store_factory = vector_store_factory
        self._pipeline_factory = pipeline_factory

    @staticmethod
    def new_session() -> SessionState:
        return SessionState()

    def upload_pdf(
        self, pdf_path: str | Path | None, state: SessionState | None
    ) -> SessionOperation:
        session = state or self.new_session()
        if pdf_path is None:
            return SessionOperation(session, "Choose a PDF to process.", False)

        # Fail closed: discard the old session document and chat before processing
        # any replacement, including an invalid or unreadable upload.
        session.document_name = None
        session.conversation.clear()
        path = Path(pdf_path)
        try:
            store = self._vector_store_factory(session.session_id)
            store.reset()
            session.cleanup_pending = False
        except Exception as exc:
            session.cleanup_pending = True
            logger.error(
                "Could not clear previous document index for session %s "
                "(%s)",
                session.session_id,
                type(exc).__name__,
            )
            return SessionOperation(
                session,
                "The previous document index could not be cleared. "
                "Questions are disabled for safety; try resetting again.",
                False,
            )

        if path.suffix.lower() != ".pdf":
            return SessionOperation(
                session, "Invalid file: upload a file with a .pdf extension.", False
            )
        try:
            store.index_pdf(path)
        except PDFProcessingError as exc:
            return SessionOperation(session, str(exc), False)
        except Exception as exc:
            logger.error(
                "Could not process PDF for session %s (%s)",
                session.session_id,
                type(exc).__name__,
            )
            try:
                store.reset()
                session.cleanup_pending = False
            except Exception as cleanup_exc:
                session.cleanup_pending = True
                logger.error(
                    "Could not clear failed PDF index for session %s (%s)",
                    session.session_id,
                    type(cleanup_exc).__name__,
                )
            return SessionOperation(
                session,
                "The PDF could not be processed or indexed. "
                "Check the file and local model setup, then try again.",
                False,
            )

        session.document_name = path.name
        return SessionOperation(
            session,
            f"Processed {path.name}. You can now ask questions.",
            True,
        )

    def ask(
        self, question: str, state: SessionState | None
    ) -> tuple[SessionState, RAGResult]:
        session = state or self.new_session()
        if not session.document_name:
            return session, RAGResult(
                answer="Upload and process a newspaper PDF before asking a question.",
                citations=[],
                status="no_document",
            )
        if not question or not question.strip():
            return session, RAGResult(
                answer="Please enter a question about the uploaded newspaper.",
                citations=[],
                status="invalid_question",
            )

        try:
            store = self._vector_store_factory(session.session_id)
            pipeline = self._pipeline_factory(store)
            result = pipeline.answer(question, history=tuple(session.conversation))
        except Exception as exc:
            logger.error(
                "Question failed for session %s (%s)",
                session.session_id,
                type(exc).__name__,
            )
            return session, RAGResult(
                answer="The question could not be processed. Check local services "
                "and try again.",
                citations=[],
                status="error",
                error="A local retrieval or inference error occurred.",
            )

        if result.status in ("answered", "answered_uncited"):
            session.conversation.append(
                ConversationTurn(user=question.strip(), assistant=result.answer)
            )
        return session, result

    def clear_chat(self, state: SessionState | None) -> SessionState:
        session = state or self.new_session()
        session.conversation.clear()
        return session

    def reset_document(self, state: SessionState | None) -> SessionOperation:
        session = state or self.new_session()
        session.document_name = None
        session.conversation.clear()
        try:
            self._vector_store_factory(session.session_id).reset()
            session.cleanup_pending = False
        except Exception as exc:
            session.cleanup_pending = True
            logger.error(
                "Could not reset document index for session %s (%s)",
                session.session_id,
                type(exc).__name__,
            )
            return SessionOperation(
                session,
                "The session is disabled, but its persistent index could not be "
                "cleared. Retry reset; local ChromaDB files may remain.",
                False,
            )
        return SessionOperation(
            session,
            "Document index and chat cleared for this session. Persistent local "
            "ChromaDB files may remain.",
            True,
        )

    def cleanup_session(self, state: SessionState | None) -> None:
        """Best-effort clear of a session collection when Gradio expires state."""
        if state is None:
            return
        cleanup_needed = state.document_name is not None or state.cleanup_pending
        state.document_name = None
        state.conversation.clear()
        if not cleanup_needed:
            return
        try:
            self._vector_store_factory(state.session_id).reset()
            state.cleanup_pending = False
        except Exception as exc:
            state.cleanup_pending = True
            logger.error(
                "Could not clean expired session index for session %s (%s)",
                state.session_id,
                type(exc).__name__,
            )
