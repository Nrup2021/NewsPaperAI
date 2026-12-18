"""Page-aware text chunking with LlamaIndex's sentence splitter."""

from __future__ import annotations

from collections.abc import Sequence

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode

from src.config import settings
from src.pdf_processor import ExtractedPage


class ChunkingError(ValueError):
    """Raised when source page provenance cannot be mapped to a chunk."""


def chunk_pages(
    pages: Sequence[ExtractedPage],
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
    source_name: str | None = None,
) -> list[TextNode]:
    """Split pages into chunks, retaining every page contributing to a chunk."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size."
        )

    text_parts: list[str] = []
    page_spans: list[tuple[int, int, int]] = []
    offset = 0
    for page in pages:
        page_text = page.text.strip()
        if not page_text:
            continue
        if text_parts:
            text_parts.append(" ")
            offset += 1
        start = offset
        text_parts.append(page_text)
        offset += len(page_text)
        page_spans.append((start, offset, page.page_number))

    full_text = "".join(text_parts)
    if not full_text:
        return []

    splitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_text(full_text)
    nodes: list[TextNode] = []
    search_offset = 0
    previous_end = 0
    for chunk in chunks:
        search_offset = max(search_offset, previous_end - len(chunk) + 1)
        start = full_text.find(chunk, search_offset)
        if start < 0:
            raise ChunkingError(
                "Unable to map a generated chunk back to its source pages."
            )
        end = start + len(chunk)
        if end <= previous_end:
            raise ChunkingError("Generated chunks do not advance through the source.")
        source_pages = [
            page_number
            for page_start, page_end, page_number in page_spans
            if page_start < end and page_end > start
        ]
        if not source_pages:
            raise ChunkingError("A generated chunk has no source page metadata.")

        metadata: dict[str, str | int] = {
            "page_number": source_pages[0],
            "page_numbers": ",".join(str(number) for number in source_pages),
        }
        if source_name:
            metadata["source_name"] = source_name
        nodes.append(TextNode(text=chunk, metadata=metadata))
        search_offset = start + 1
        previous_end = end

    return nodes
