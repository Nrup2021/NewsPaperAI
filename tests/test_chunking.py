"""Tests for sentence chunking and source-page metadata."""

import pytest

from src.chunking import chunk_pages
from src.pdf_processor import ExtractedPage


def test_chunk_metadata_preserves_page_spanning_provenance() -> None:
    pages = [
        ExtractedPage(
            page_number=1,
            text="The newspaper reports a major storm approaching the coast",
        ),
        ExtractedPage(
            page_number=2,
            text="and officials issued evacuation orders for nearby communities.",
        ),
    ]

    nodes = chunk_pages(
        pages,
        chunk_size=10,
        chunk_overlap=2,
        source_name="edition.pdf",
    )

    assert nodes
    assert any(node.metadata["page_numbers"] == "1,2" for node in nodes)
    assert all(node.metadata["source_name"] == "edition.pdf" for node in nodes)
    assert all(node.metadata["page_number"] in (1, 2) for node in nodes)


def test_chunks_have_configured_overlap() -> None:
    pages = [
        ExtractedPage(
            page_number=4,
            text="one two three four five six seven eight nine ten eleven twelve",
        )
    ]

    nodes = chunk_pages(pages, chunk_size=6, chunk_overlap=2)

    assert len(nodes) > 1
    first_words = set(nodes[0].text.split())
    second_words = set(nodes[1].text.split())
    assert len(first_words & second_words) >= 2
    assert all(node.metadata["page_numbers"] == "4" for node in nodes)


def test_empty_pages_are_skipped_without_losing_page_numbers() -> None:
    pages = [
        ExtractedPage(page_number=1, text=""),
        ExtractedPage(page_number=2, text="A brief report."),
        ExtractedPage(page_number=3, text=""),
    ]

    nodes = chunk_pages(pages, chunk_size=20, chunk_overlap=0)

    assert len(nodes) == 1
    assert nodes[0].metadata["page_number"] == 2
    assert nodes[0].metadata["page_numbers"] == "2"


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (10, -1), (10, 10)],
)
def test_rejects_invalid_chunk_parameters(
    chunk_size: int, chunk_overlap: int
) -> None:
    with pytest.raises(ValueError):
        chunk_pages(
            [ExtractedPage(page_number=1, text="Report.")],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
