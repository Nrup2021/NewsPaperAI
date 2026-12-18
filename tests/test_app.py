"""Tests for Gradio view construction and safe source presentation."""

import gradio as gr
from llama_index.core.schema import NodeWithScore, TextNode

from app import _citation_html, _diagnostics_text, build_app
from src.citations import build_citations
from src.rag_pipeline import RAGResult


def test_source_panel_escapes_untrusted_filename_and_excerpt() -> None:
    source = NodeWithScore(
        node=TextNode(
            text="<script>alert('x')</script>",
            metadata={
                "page_number": 4,
                "page_numbers": "4,5",
                "source_name": "<img src=x>",
            },
        ),
        score=0.8,
    )
    result = RAGResult(
        answer="Some answer",
        citations=build_citations([source]),
        status="answered",
    )

    rendered = _citation_html(result)

    assert "&lt;img src=x&gt;" in rendered
    assert "&lt;script&gt;" in rendered
    assert "<img src=x>" not in rendered
    assert "Page 4, 5" in rendered


def test_diagnostics_show_actual_cited_pages_and_status() -> None:
    result = RAGResult(
        answer="Answer",
        citations=build_citations(
            [
                NodeWithScore(
                    node=TextNode(
                        text="Evidence",
                        metadata={"page_number": 8, "source_name": "paper.pdf"},
                    ),
                    score=0.9,
                )
            ]
        ),
        status="answered",
    )

    text = _diagnostics_text(result)

    assert "Retrieval status: answered" in text
    assert "Source pages: 8" in text


def test_build_app_registers_session_and_action_handlers() -> None:
    demo = build_app()

    assert isinstance(demo, gr.Blocks)
    assert len(demo.config["dependencies"]) >= 6
    assert demo.config["analytics_enabled"] is False
