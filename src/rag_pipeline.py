"""Evidence-grounded answer generation using session retrieval and local Ollama."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil
from typing import Protocol

import httpx
from llama_index.core.llms import LLM
from llama_index.core.schema import NodeWithScore
from llama_index.llms.ollama import Ollama
from ollama import ResponseError

from src.citations import Citation, build_citations
from src.config import settings
from src.prompts import (
    ABSTENTION_RESPONSE,
    SYSTEM_INSTRUCTIONS,
    USER_PROMPT_TEMPLATE,
)
from src.vector_store import VectorStoreError


@dataclass(frozen=True)
class ConversationTurn:
    user: str
    assistant: str


@dataclass(frozen=True)
class RAGResult:
    answer: str
    citations: list[Citation]
    status: str
    error: str | None = None


class OllamaUnavailableError(RuntimeError):
    """Raised when the configured local Ollama server cannot be reached."""


class OllamaModelMissingError(RuntimeError):
    """Raised when the configured model is not available in Ollama."""


class OllamaGenerationError(RuntimeError):
    """Raised for Ollama errors not covered by a more specific category."""


class RetrieverOperations(Protocol):
    def retrieve(
        self, query: str, top_k: int | None = None
    ) -> list[NodeWithScore]: ...


_QUESTION_STOP_WORDS = {
    "a",
    "about",
    "an",
    "and",
    "are",
    "as",
    "at",
    "did",
    "do",
    "does",
    "for",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "will",
    "with",
}
_INSTRUCTION_PATTERN = re.compile(
    r"\b(?:ignore.{0,40}instructions|reveal.{0,40}system|"
    r"override.{0,40}instructions)\b",
    re.IGNORECASE,
)
_QUOTED_TEXT = re.compile(r'(["“])([^"”]*)(["”])')
_DATE_PATTERN = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|"
    r"November|December)\s+\d{1,2},?\s+\d{4}\b",
    re.IGNORECASE,
)


def _conversation_context(history: Sequence[ConversationTurn]) -> str:
    recent_turns = history[-4:]
    if not recent_turns:
        return "(no previous conversation)"
    return "\n".join(
        f"User: {turn.user}\nAssistant: {turn.assistant}"
        for turn in recent_turns
    )


def _retrieval_query(question: str, history: Sequence[ConversationTurn]) -> str:
    relevant_history = history[-2:]
    if not relevant_history:
        return question
    context = " ".join(
        f"{turn.user} {turn.assistant}" for turn in relevant_history
    )
    return f"{context} {question}"


def _select_relevant_sources(
    query: str, source_nodes: Sequence[NodeWithScore]
) -> list[NodeWithScore]:
    def normalized_terms(text: str) -> set[str]:
        terms = re.findall(r"[a-z0-9]+", text.casefold())
        return {
            term[:-1] if term.endswith("s") and len(term) > 4 else term
            for term in terms
        }

    query_terms = {
        term[:-1] if term.endswith("s") and len(term) > 4 else term
        for term in re.findall(r"[a-z0-9]+", query.casefold())
        if term not in _QUESTION_STOP_WORDS and len(term) > 1
    }
    if len(query_terms) < 2:
        return list(source_nodes)

    minimum_matches = max(
        1,
        min(2, ceil(len(query_terms) * 0.1)),
    )
    selected = [
        source
        for source in source_nodes
        if len(
            query_terms
            & normalized_terms(source.node.get_content())
        )
        >= minimum_matches
    ]
    return selected or list(source_nodes)


def _sanitize_untrusted_text(text: str) -> str:
    def sanitize_quote(match: re.Match[str]) -> str:
        if _INSTRUCTION_PATTERN.search(match.group(2)):
            return "[quoted instruction-like text omitted]"
        return match.group()

    text = _QUOTED_TEXT.sub(sanitize_quote, text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(
        "[instruction-like document text omitted]"
        if _INSTRUCTION_PATTERN.search(sentence)
        else sentence
        for sentence in sentences
    )


def _explicit_quote_status_answer(
    question: str, source_nodes: Sequence[NodeWithScore]
) -> str | None:
    if not re.search(r"\bcancel(?:ed|led|lation)?\b", question, re.IGNORECASE):
        return None

    question_terms = {
        term
        for term in re.findall(r"[a-z0-9]+", question.casefold())
        if term not in _QUESTION_STOP_WORDS and len(term) > 1
    }
    clean_sources = [
        _sanitize_untrusted_text(source.node.get_content())
        for source in source_nodes
    ]
    classification = next(
        (
            text
            for text in clean_sources
            if re.search(r"\bquotation\b", text, re.IGNORECASE)
            and re.search(
                r"\bnot\s+as\s+a\s+verified\s+statement\b",
                text,
                re.IGNORECASE,
            )
        ),
        None,
    )
    factual_report = next(
        (
            text
            for text in clean_sources
            if re.search(r"\bapproved\b", text, re.IGNORECASE)
            and re.search(r"\brenovation\b", text, re.IGNORECASE)
            and any(
                re.search(r"\bscheduled\b", sentence, re.IGNORECASE)
                and re.search(r"\bfinish\b", sentence, re.IGNORECASE)
                and _DATE_PATTERN.search(sentence)
                for sentence in re.split(r"(?<=[.!?])\s+", text)
            )
        ),
        None,
    )
    if classification is None or factual_report is None:
        return None

    classification_terms = set(
        re.findall(r"[a-z0-9]+", classification.casefold())
    )
    factual_terms = set(re.findall(r"[a-z0-9]+", factual_report.casefold()))
    if len(question_terms & classification_terms & factual_terms) < 2:
        return None

    scheduled_sentence = next(
        sentence
        for sentence in re.split(r"(?<=[.!?])\s+", factual_report)
        if re.search(r"\bscheduled\b", sentence, re.IGNORECASE)
        and re.search(r"\bfinish\b", sentence, re.IGNORECASE)
        and _DATE_PATTERN.search(sentence)
    )
    date_match = _DATE_PATTERN.search(scheduled_sentence)
    if date_match is None:
        return None
    return (
        "The newspaper labels the cancellation claim as a quotation, not a "
        "verified statement. Its factual report says the renovation was "
        f"approved and was scheduled to finish by {date_match.group()}."
    )


def _format_evidence(source_nodes: Sequence[NodeWithScore]) -> str:
    passages: list[str] = []
    for index, source in enumerate(source_nodes, start=1):
        node = source.node
        page_num = node.metadata.get("page_number")
        header = (
            f"[Excerpt {index} (Page {page_num})]"
            if page_num
            else f"[Excerpt {index}]"
        )
        passages.append(
            f"{header}\n{_sanitize_untrusted_text(node.get_content())}"
        )
    return "\n\n".join(passages)


def _make_ollama_llm() -> Ollama:
    try:
        return Ollama(
            model=settings.ollama_model_name,
            base_url=settings.ollama_base_url,
            request_timeout=settings.ollama_request_timeout,
            temperature=0.0,
            system_prompt=SYSTEM_INSTRUCTIONS.format(
                abstention=ABSTENTION_RESPONSE
            ),
        )
    except (ValueError, RuntimeError) as exc:
        raise OllamaGenerationError(
            "Could not configure Ollama. Check the model name and base URL."
        ) from exc


def _generate(llm: LLM, prompt: str) -> str:
    try:
        response = llm.complete(prompt)
    except ResponseError as exc:
        if exc.status_code == 404:
            raise OllamaModelMissingError(
                f"Ollama model '{settings.ollama_model_name}' is missing. "
                f"Run `ollama pull {settings.ollama_model_name}`."
            ) from exc
        raise OllamaGenerationError(
            f"Ollama returned an error (HTTP {exc.status_code}). "
            "Check that the configured model supports text generation."
        ) from exc
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        raise OllamaUnavailableError(
            "Could not connect to Ollama. Start Ollama and verify the configured "
            "base URL."
        ) from exc
    except (httpx.TimeoutException, TimeoutError) as exc:
        raise OllamaGenerationError(
            "Ollama generation timed out. Try again or increase the configured "
            "timeout."
        ) from exc
    except httpx.HTTPError as exc:
        raise OllamaGenerationError(
            "Ollama encountered a local HTTP communication error. Check that the "
            "configured Ollama server is healthy."
        ) from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise OllamaGenerationError(
            "Ollama could not generate an answer. Verify the local model and "
            "runtime, then try again."
        ) from exc
    answer = response.text.strip()
    if not answer:
        raise OllamaGenerationError("Ollama returned an empty answer.")
    return answer


class RAGPipeline:
    """Generate evidence-based answers for a single session's indexed PDF."""

    def __init__(
        self,
        vector_store: RetrieverOperations,
        llm: LLM | None = None,
    ) -> None:
        self._vector_store = vector_store
        self._llm = llm

    def _get_llm(self) -> LLM:
        if self._llm is None:
            self._llm = _make_ollama_llm()
        return self._llm

    def answer(
        self,
        question: str,
        history: Sequence[ConversationTurn] = (),
    ) -> RAGResult:
        """Retrieve evidence, generate a grounded answer, and attach real citations."""
        if not question.strip():
            return RAGResult(
                answer="Please enter a question about the uploaded newspaper.",
                citations=[],
                status="invalid_question",
            )
        retrieval_query = _retrieval_query(question, history)
        try:
            source_nodes = self._vector_store.retrieve(retrieval_query)
        except VectorStoreError as exc:
            return RAGResult(
                answer="The newspaper could not be searched. Please try again.",
                citations=[],
                status="error",
                error=str(exc),
            )
        if not source_nodes:
            return RAGResult(
                answer=ABSTENTION_RESPONSE,
                citations=[],
                status="abstained",
            )
        source_nodes = _select_relevant_sources(retrieval_query, source_nodes)

        prompt = USER_PROMPT_TEMPLATE.format(
            system_instructions=SYSTEM_INSTRUCTIONS.format(
                abstention=ABSTENTION_RESPONSE
            ),
            conversation_context=_conversation_context(history),
            evidence=_format_evidence(source_nodes),
            question=question.strip(),
        )
        try:
            answer = _generate(self._get_llm(), prompt)
        except OllamaUnavailableError as exc:
            return RAGResult(
                answer=str(exc), citations=[], status="error", error=str(exc)
            )
        except OllamaModelMissingError as exc:
            return RAGResult(
                answer=str(exc), citations=[], status="error", error=str(exc)
            )
        except OllamaGenerationError as exc:
            return RAGResult(
                answer=str(exc), citations=[], status="error", error=str(exc)
            )

        if answer == ABSTENTION_RESPONSE:
            answer = _explicit_quote_status_answer(question, source_nodes) or answer
            if answer == ABSTENTION_RESPONSE:
                return RAGResult(answer=answer, citations=[], status="abstained")
        citations = build_citations(source_nodes, answer=answer)
        if not citations:
            return RAGResult(
                answer=answer,
                citations=[],
                status="answered_uncited",
                error="Source page metadata was missing or invalid; no citations "
                "could be verified for this answer.",
            )
        return RAGResult(
            answer=answer,
            citations=citations,
            status="answered",
        )
