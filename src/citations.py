"""Validated citation records derived from retrieved source nodes."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

from llama_index.core.schema import NodeWithScore

_STOP_WORDS = {
    "a",
    "about",
    "after",
    "all",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "did",
    "do",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "they",
    "this",
    "to",
    "was",
    "were",
    "will",
    "with",
    "approved",
    "finish",
    "finished",
    "project",
    "projects",
    "report",
    "schedule",
    "scheduled",
    "town",
}
_FACTUAL_ANCHOR = re.compile(
    r"(?:"
    r"\b(?:January|February|March|April|May|June|July|August|September|October|"
    r"November|December)\s+\d{1,2}(?:,\s*\d{4})?"
    r"|\$\s*\d[\d,.]*(?:\s*(?:million|billion))?"
    r"|\b\d{1,2}:\d{2}\s*(?:a\.?m\.?|p\.?m\.?)?"
    r")",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")


@dataclass(frozen=True)
class Citation:
    page_numbers: tuple[int, ...]
    excerpt: str
    source_name: str | None = None


def _source_pages(metadata: dict[str, object]) -> tuple[int, ...]:
    raw_pages = metadata.get("page_numbers")
    if raw_pages is not None:
        try:
            pages = tuple(
                sorted(
                    {
                        int(page.strip())
                        for page in str(raw_pages).split(",")
                        if page.strip()
                    }
                )
            )
        except ValueError:
            return ()
    elif "page_number" in metadata:
        try:
            pages = (int(metadata["page_number"]),)
        except (TypeError, ValueError):
            return ()
    else:
        return ()

    if not pages or pages[0] <= 0:
        return ()
    if "page_number" in metadata:
        try:
            if int(metadata["page_number"]) != pages[0]:
                return ()
        except (TypeError, ValueError):
            return ()
    return pages


def _answer_terms(answer: str) -> set[str]:
    return {
        term
        for term in re.findall(r"[a-z0-9]+", answer.casefold())
        if term not in _STOP_WORDS and len(term) > 1
    }


def _normalized_phrase(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def _answer_anchors(answer: str) -> list[str]:
    matches = list(_FACTUAL_ANCHOR.finditer(answer))
    anchors = [
        _normalized_phrase(match.group())
        for match in matches
        if _normalized_phrase(match.group())
    ]
    for number in _NUMBER.finditer(answer):
        num_str = number.group()
        if len(num_str) > 1 and num_str not in {"10", "20", "30"}:
            anchors.append(num_str)
        following = answer[number.start() : number.end() + 20]
        preceding = answer[max(0, number.start() - 20) : number.end()]
        for phrase in (following, preceding):
            normalized = _normalized_phrase(phrase)
            if normalized:
                anchors.append(normalized)
    return list(dict.fromkeys(anchors))


def _supported_excerpt(
    text: str, answer: str, answer_terms: set[str], excerpt_chars: int
) -> str | None:
    normalized_text = " ".join(text.split())
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“])", normalized_text)
    anchors = _answer_anchors(answer)
    anchored_sentences = [
        sentence
        for sentence in sentences
        if any(anchor in _normalized_phrase(sentence) for anchor in anchors)
    ]
    min_overlap = max(2, min(4, math.ceil(len(answer_terms) * 0.08)))
    candidates = anchored_sentences if anchored_sentences else sentences

    supported: list[tuple[int, str]] = []
    for sentence in candidates:
        terms = _answer_terms(sentence)
        overlap = len(answer_terms & terms)
        if overlap >= min_overlap:
            supported.append((overlap, sentence))

    if not supported and anchored_sentences:
        for sentence in sentences:
            terms = _answer_terms(sentence)
            overlap = len(answer_terms & terms)
            if overlap >= min_overlap:
                supported.append((overlap, sentence))

    if not supported:
        return None
    supported.sort(key=lambda item: item[0], reverse=True)
    selected: list[str] = []
    length = 0
    for _, sentence in supported:
        additional_length = len(sentence) + (1 if selected else 0)
        if length + additional_length > excerpt_chars:
            if not selected:
                selected.append(sentence[:excerpt_chars].rstrip())
            break
        selected.append(sentence)
        length += additional_length
    return " ".join(selected) or None


def build_citations(
    source_nodes: Iterable[NodeWithScore],
    excerpt_chars: int = 360,
    answer: str | None = None,
) -> list[Citation]:
    """Create citations only from valid metadata and answer-relevant excerpts."""
    if excerpt_chars <= 0:
        raise ValueError("excerpt_chars must be a positive integer.")

    answer_terms = _answer_terms(answer) if answer is not None else set()
    citations: list[Citation] = []
    seen: set[str] = set()
    for source in source_nodes:
        node = source.node
        pages = _source_pages(node.metadata)
        if answer is None:
            excerpt = " ".join(node.get_content().split())[:excerpt_chars].strip()
        else:
            excerpt = _supported_excerpt(
                node.get_content(), answer, answer_terms, excerpt_chars
            )
        if not pages or not excerpt or node.node_id in seen:
            continue
        seen.add(node.node_id)
        source_name = node.metadata.get("source_name")
        citations.append(
            Citation(
                page_numbers=pages,
                excerpt=excerpt,
                source_name=str(source_name) if source_name else None,
            )
        )
    return citations
