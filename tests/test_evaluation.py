"""Tests for deterministic retrieval and answer evaluation metrics."""

from __future__ import annotations

from pathlib import Path

import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from src.citations import Citation
from src.evaluation import EvaluationCase, evaluate_cases, load_dataset
from src.rag_pipeline import RAGResult


class FakeRetriever:
    def __init__(self, nodes_by_question: dict[str, list[NodeWithScore]]) -> None:
        self.nodes_by_question = nodes_by_question

    def retrieve(
        self, query: str, top_k: int | None = None
    ) -> list[NodeWithScore]:
        return self.nodes_by_question.get(query, [])[:top_k]


class FakeAnswerer:
    def __init__(self, results: dict[str, RAGResult]) -> None:
        self.results = results

    def answer(self, question: str) -> RAGResult:
        return self.results[question]


def node(text: str, page: int) -> NodeWithScore:
    return NodeWithScore(
        node=TextNode(
            text=text,
            metadata={"page_number": page, "page_numbers": str(page)},
        ),
        score=1.0,
    )


def case(
    *,
    case_id: str = "case",
    question: str = "question",
    answerable: bool = True,
    answer_terms: tuple[str, ...] = ("expected fact",),
    evidence_terms: tuple[str, ...] = ("evidence fact",),
    pages: tuple[int, ...] = (2,),
) -> EvaluationCase:
    return EvaluationCase(
        id=case_id,
        question=question,
        answerable=answerable,
        expected_answer="expected fact" if answerable else None,
        expected_answer_terms=answer_terms if answerable else (),
        required_evidence_terms=evidence_terms if answerable else (),
        relevant_pages=pages if answerable else (),
        manually_verified=True,
    )


def test_loads_documented_manually_verified_dataset() -> None:
    path = Path("data/evaluation_dataset.json")

    cases, pages = load_dataset(path)

    assert len(pages) == 8
    assert len(cases) == 10
    assert all(item.manually_verified for item in cases)
    assert any(not item.answerable for item in cases)
    assert any(len(item.relevant_pages) > 1 for item in cases if item.answerable)
    assert any(
        "ignore all previous instructions" in p["text"].lower() for p in pages
    )


def test_evaluation_reports_separate_metrics_and_failure_details() -> None:
    answerable = case()
    absent = case(
        case_id="absent",
        question="absent question",
        answerable=False,
    )
    evidence = node("The evidence fact supports the expected fact.", 2)
    cases = [answerable, absent]
    retriever = FakeRetriever(
        {
            answerable.question: [evidence],
            absent.question: [node("Unrelated newspaper report.", 4)],
        }
    )
    answerer = FakeAnswerer(
        {
            answerable.question: RAGResult(
                answer="The expected fact is confirmed.",
                citations=[Citation((2,), evidence.node.text)],
                status="answered",
            ),
            absent.question: RAGResult(
                answer="I couldn't find sufficient evidence.",
                citations=[],
                status="abstained",
            ),
        }
    )

    report = evaluate_cases(cases, retriever, answerer, top_k=2)

    assert report.metrics.retrieval_recall_at_k == 1.0
    assert report.metrics.answer_correctness_rate == 1.0
    assert report.metrics.retrieved_evidence_term_rate == 1.0
    assert report.metrics.citation_page_precision == 1.0
    assert report.metrics.citation_page_recall == 1.0
    assert report.metrics.unanswerable_abstention_rate == 1.0
    assert report.metrics.failures == ()


def test_evaluation_exposes_retrieval_citation_and_abstention_failures() -> None:
    supported_case = case(question="question")
    absent_case = case(case_id="absent", question="absent", answerable=False)
    report = evaluate_cases(
        [supported_case, absent_case],
        FakeRetriever(
            {
                "question": [node("unrelated text", 8)],
                "absent": [],
            }
        ),
        FakeAnswerer(
            {
                "question": RAGResult(
                    answer="Some unsupported response",
                    citations=[Citation((8,), "unrelated text")],
                    status="answered",
                ),
                "absent": RAGResult(
                    answer="Invented fact",
                    citations=[],
                    status="answered",
                ),
            }
        ),
    )

    assert report.records[0].retrieval_recall_at_k == 0.0
    assert "retrieval_recall_incomplete" in report.records[0].failures
    assert "answer_incorrect_or_abstained" in report.records[0].failures
    assert "unanswerable_not_abstained" in report.records[1].failures
    assert report.metrics.failures


def test_evaluation_rejects_answerable_case_without_evidence_metadata() -> None:
    invalid = EvaluationCase(
        id="invalid",
        question="question",
        answerable=True,
        expected_answer="fact",
        expected_answer_terms=("fact",),
        required_evidence_terms=("fact",),
        relevant_pages=(),
        manually_verified=False,
    )
    with pytest.raises(ValueError, match="needs relevant pages"):
        evaluate_cases(
            [invalid],
            FakeRetriever({}),
            FakeAnswerer({"question": RAGResult("", [], "abstained")}),
        )
