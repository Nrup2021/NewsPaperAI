"""Gradio user interface for local Newspaper AI question answering."""

from __future__ import annotations

import html
import logging

import gradio as gr
import gradio_client.utils as client_utils

from src.config import settings
from src.rag_pipeline import RAGResult
from src.session_manager import SessionManager, SessionState

_orig_json_schema = client_utils._json_schema_to_python_type


def _safe_json_schema_to_python_type(
    schema: object, defs: dict[str, object] | None = None
) -> str:
    if isinstance(schema, bool):
        return "Any"
    return _orig_json_schema(schema, defs)


client_utils._json_schema_to_python_type = _safe_json_schema_to_python_type


def _citation_html(result: RAGResult) -> str:
    if not result.citations:
        return (
            "<p class='empty-state'>"
            "No verified source citations for this answer.</p>"
        )

    sections: list[str] = []
    for citation in result.citations:
        pages = ", ".join(str(page) for page in citation.page_numbers)
        source_name = html.escape(citation.source_name or "Uploaded newspaper")
        excerpt = html.escape(citation.excerpt)
        sections.append(
            "<details class='source-card'>"
            f"<summary>Page {pages} · {source_name}</summary>"
            f"<blockquote>{excerpt}</blockquote>"
            "</details>"
        )
    return "\n".join(sections)


def _diagnostics_text(result: RAGResult) -> str:
    pages = sorted(
        {
            page
            for citation in result.citations
            for page in citation.page_numbers
        }
    )
    page_summary = ", ".join(str(page) for page in pages) if pages else "none"
    details = [f"Retrieval status: {result.status}", f"Source pages: {page_summary}"]
    if result.error:
        details.append(f"Details: {result.error}")
    return "\n\n".join(details)


def _chat_entry(role: str, content: str) -> dict[str, str]:
    return {"role": role, "content": content}


def build_app(manager: SessionManager | None = None) -> gr.Blocks:
    """Create the interface; session data itself remains in Gradio State."""
    session_manager = manager or SessionManager()

    def initialize_session(state: SessionState | None) -> SessionState:
        return state or session_manager.new_session()

    def process_upload(
        upload: str | None, state: SessionState | None
    ) -> tuple[SessionState, str, str, list[dict[str, str]], str, str]:
        operation = session_manager.upload_pdf(upload, state)
        document_label = (
            f"Loaded: {operation.state.document_name}"
            if operation.success and operation.state.document_name
            else "No document loaded"
        )
        return (
            operation.state,
            operation.message,
            document_label,
            [],
            "<p class='empty-state'>Sources will appear after you ask a question.</p>",
            "Retrieval status: document processed"
            if operation.success
            else f"Retrieval status: not ready\n\nDetails: {operation.message}",
        )

    def submit_question(
        question: str,
        chat_history: list[dict[str, str]] | None,
        state: SessionState | None,
    ) -> tuple[SessionState, list[dict[str, str]], str, str, str]:
        session, result = session_manager.ask(question, state)
        messages = list(chat_history or [])
        if question and question.strip():
            messages.append(_chat_entry("user", question.strip()))
        messages.append(_chat_entry("assistant", result.answer))
        return (
            session,
            messages,
            "",
            _citation_html(result),
            _diagnostics_text(result),
        )

    def clear_conversation(
        state: SessionState | None,
    ) -> tuple[SessionState, list[dict[str, str]], str, str, str]:
        session = session_manager.clear_chat(state)
        return (
            session,
            [],
            "Chat cleared. The current document remains loaded."
            if session.document_name
            else "Chat cleared. Upload and process a PDF to begin.",
            "<p class='empty-state'>Sources will appear after you ask a question.</p>",
            "Retrieval status: chat cleared",
        )

    def reset_document(
        state: SessionState | None,
    ) -> tuple[
        SessionState,
        None,
        str,
        str,
        list[dict[str, str]],
        str,
        str,
    ]:
        operation = session_manager.reset_document(state)
        return (
            operation.state,
            None,
            operation.message,
            "No document loaded",
            [],
            "<p class='empty-state'>Sources will appear after you ask a question.</p>",
            "Retrieval status: no document loaded",
        )

    css = """
    .gradio-container {max-width: 1180px !important; margin: auto !important;}
    .hero {padding: 1.4rem 0 0.6rem;}
    .hero h1 {margin-bottom: 0.25rem;}
    .source-card {border: 1px solid var(--border-color-primary); border-radius: 8px;
                  padding: 0.7rem 0.9rem; margin: 0.5rem 0;}
    .source-card summary {cursor: pointer; font-weight: 600;}
    .source-card blockquote {margin: 0.8rem 0 0; padding-left: 0.8rem;
                             border-left: 3px solid var(--color-accent);}
    .empty-state {color: var(--body-text-color-subdued); font-size: 0.92rem;}
    """

    with gr.Blocks(
        title="Newspaper AI",
        css=css,
        analytics_enabled=False,
    ) as demo:
        session_state = gr.State(
            value=None,
            delete_callback=session_manager.cleanup_session,
        )
        gr.Markdown(
            "# Newspaper AI\n"
            "Ask questions about one newspaper PDF at a time. "
            "Your document and answers are processed locally.",
            elem_classes=["hero"],
        )

        with gr.Row():
            with gr.Column(scale=1, min_width=280):
                upload = gr.File(
                    label="Newspaper PDF",
                    file_types=[".pdf"],
                    file_count="single",
                    type="filepath",
                )
                process_button = gr.Button("Process PDF", variant="primary")
                document_status = gr.Textbox(
                    value="No document loaded",
                    label="Document",
                    interactive=False,
                )
                operation_status = gr.Textbox(
                    value="Upload a text-based PDF to get started.",
                    label="Processing status",
                    interactive=False,
                )
                with gr.Row():
                    clear_button = gr.Button("Clear chat")
                    reset_button = gr.Button("Reset document", variant="stop")
                with gr.Accordion("Diagnostics", open=False):
                    diagnostics = gr.Markdown("Retrieval status: not ready")
            with gr.Column(scale=2, min_width=420):
                chatbot = gr.Chatbot(
                    label="Conversation",
                    type="messages",
                    height=430,
                    placeholder=(
                        "Process a newspaper PDF, then ask a question. "
                        "Answers include verifiable source pages."
                    ),
                )
                with gr.Row():
                    question = gr.Textbox(
                        label="Question",
                        placeholder="What are the main stories in this edition?",
                        scale=5,
                        lines=1,
                    )
                    ask_button = gr.Button("Ask", variant="primary", scale=1)
                with gr.Accordion("Sources for the latest answer", open=True):
                    sources = gr.HTML(
                        "<p class='empty-state'>"
                        "Sources will appear after you ask a question."
                        "</p>"
                    )

        demo.load(
            initialize_session,
            inputs=[session_state],
            outputs=[session_state],
        )
        process_button.click(
            process_upload,
            inputs=[upload, session_state],
            outputs=[
                session_state,
                operation_status,
                document_status,
                chatbot,
                sources,
                diagnostics,
            ],
            show_progress="full",
        )
        ask_button.click(
            submit_question,
            inputs=[question, chatbot, session_state],
            outputs=[session_state, chatbot, question, sources, diagnostics],
            show_progress="full",
        )
        question.submit(
            submit_question,
            inputs=[question, chatbot, session_state],
            outputs=[session_state, chatbot, question, sources, diagnostics],
            show_progress="full",
        )
        clear_button.click(
            clear_conversation,
            inputs=[session_state],
            outputs=[
                session_state,
                chatbot,
                operation_status,
                sources,
                diagnostics,
            ],
        )
        reset_button.click(
            reset_document,
            inputs=[session_state],
            outputs=[
                session_state,
                upload,
                operation_status,
                document_status,
                chatbot,
                sources,
                diagnostics,
            ],
            show_progress="full",
        )
    return demo


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    build_app().queue().launch(
        max_file_size=f"{settings.max_upload_size_mb}mb",
    )
