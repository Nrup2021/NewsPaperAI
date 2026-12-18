"""Deterministic retrieval, answer, citation, and abstention evaluation."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import fitz
from llama_index.core.schema import NodeWithScore

from src.config import settings
from src.rag_pipeline import RAGPipeline, RAGResult
from src.vector_store import SessionVectorStore


class Retriever(Protocol):
    def retrieve(
        self, query: str, top_k: int | None = None
    ) -> list[NodeWithScore]: ...


class Answerer(Protocol):
    def answer(self, question: str) -> RAGResult: ...


@dataclass(frozen=True)
class EvaluationCase:
    id: str
    question: str
    answerable: bool
    expected_answer: str | None
    expected_answer_terms: tuple[str, ...]
    required_evidence_terms: tuple[str, ...]
    relevant_pages: tuple[int, ...]
    manually_verified: bool


@dataclass(frozen=True)
class EvaluationRecord:
    case_id: str
    answerable: bool
    retrieved_pages: tuple[int, ...]
    retrieval_recall_at_k: float | None
    answer: str
    status: str
    answer_correct: bool | None
    evidence_terms_found: bool | None
    citation_pages: tuple[int, ...]
    citation_pages_correct: bool | None
    abstained_correctly: bool | None
    failures: tuple[str, ...]


@dataclass(frozen=True)
class EvaluationMetrics:
    case_count: int
    manually_verified_case_count: int
    retrieval_recall_at_k: float | None
    answer_correctness_rate: float | None
    retrieved_evidence_term_rate: float | None
    citation_page_precision: float | None
    citation_page_recall: float | None
    unanswerable_abstention_rate: float | None
    failures: tuple[dict[str, object], ...]


@dataclass(frozen=True)
class EvaluationReport:
    metrics: EvaluationMetrics
    records: tuple[EvaluationRecord, ...]


def load_dataset(
    path: str | Path,
) -> tuple[list[EvaluationCase], list[dict[str, object]]]:
    """Load cases and synthetic page text from the documented JSON dataset."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = [
        EvaluationCase(
            id=raw["id"],
            question=raw["question"],
            answerable=raw["answerable"],
            expected_answer=raw.get("expected_answer"),
            expected_answer_terms=tuple(raw.get("expected_answer_terms", [])),
            required_evidence_terms=tuple(raw.get("required_evidence_terms", [])),
            relevant_pages=tuple(raw.get("relevant_pages", [])),
            manually_verified=raw.get("manually_verified", False),
        )
        for raw in data["cases"]
    ]
    _validate_cases(cases)
    return cases, data["pages"]


def _validate_cases(cases: list[EvaluationCase]) -> None:
    for case in cases:
        if case.answerable and not case.expected_answer_terms:
            raise ValueError(
                f"Answerable case '{case.id}' needs expected answer terms."
            )
        if case.answerable and not case.relevant_pages:
            raise ValueError(f"Answerable case '{case.id}' needs relevant pages.")
        if not case.answerable and case.relevant_pages:
            raise ValueError(
                f"Unanswerable case '{case.id}' cannot have relevant pages."
            )


def _node_pages(nodes: list[NodeWithScore]) -> set[int]:
    pages: set[int] = set()
    for scored_node in nodes:
        metadata = scored_node.node.metadata
        raw_pages = metadata.get("page_numbers")
        if raw_pages is None:
            raw_pages = metadata.get("page_number")
        try:
            candidates = (
                str(raw_pages).split(",")
                if isinstance(raw_pages, str)
                else [str(raw_pages)]
            )
            parsed_pages = {int(value.strip()) for value in candidates if value.strip()}
        except (TypeError, ValueError):
            continue
        if parsed_pages and min(parsed_pages) > 0:
            pages.update(parsed_pages)
    return pages


def _contains_all(text: str, required_terms: tuple[str, ...]) -> bool:
    normalized = re.sub(r"\s+", " ", text).casefold()
    return all(
        re.sub(r"\s+", " ", term).casefold() in normalized
        for term in required_terms
    )


def _safe_retrieve(
    retriever: Retriever, question: str, top_k: int
) -> tuple[list[NodeWithScore], str | None]:
    try:
        return retriever.retrieve(question, top_k=top_k), None
    except Exception as exc:
        return [], f"retrieval_error:{type(exc).__name__}"


def evaluate_cases(
    cases: list[EvaluationCase],
    retriever: Retriever,
    answerer: Answerer,
    top_k: int = settings.retrieval_top_k,
) -> EvaluationReport:
    """Evaluate retrieval and RAG output separately with per-case failures."""
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    _validate_cases(cases)

    records: list[EvaluationRecord] = []
    failure_details: list[dict[str, object]] = []
    recall_scores: list[float] = []
    correctness_scores: list[bool] = []
    evidence_scores: list[bool] = []
    citation_true_positive = 0
    citation_count = 0
    citation_expected_count = 0
    abstention_scores: list[bool] = []

    for case in cases:
        failures: list[str] = []
        retrieved, retrieval_error = _safe_retrieve(
            retriever, case.question, top_k
        )
        if retrieval_error:
            failures.append(retrieval_error)
        retrieved_pages = _node_pages(retrieved)

        retrieval_recall: float | None = None
        if case.answerable:
            relevant_pages = set(case.relevant_pages)
            retrieval_recall = (
                len(retrieved_pages & relevant_pages) / len(relevant_pages)
                if relevant_pages
                else None
            )
            if retrieval_recall is not None:
                recall_scores.append(retrieval_recall)
                if retrieval_recall < 1:
                    failures.append("retrieval_recall_incomplete")

        combined_evidence = "\n".join(
            node.node.get_content() for node in retrieved
        )
        evidence_terms_found: bool | None = None
        if case.answerable:
            evidence_terms_found = _contains_all(
                combined_evidence, case.required_evidence_terms
            )
            evidence_scores.append(evidence_terms_found)
            if not evidence_terms_found:
                failures.append("required_evidence_not_retrieved")

        try:
            result = answerer.answer(case.question)
        except Exception as exc:
            result = RAGResult(
                answer="",
                citations=[],
                status="error",
                error=f"{type(exc).__name__}",
            )
            failures.append("generation_error")

        answer_correct: bool | None = None
        abstained_correctly: bool | None = None
        if case.answerable:
            answer_correct = (
                result.status in ("answered", "answered_uncited")
                and _contains_all(result.answer, case.expected_answer_terms)
            )
            correctness_scores.append(answer_correct)
            if not answer_correct:
                failures.append("answer_incorrect_or_abstained")
        else:
            abstained_correctly = result.status == "abstained"
            abstention_scores.append(abstained_correctly)
            if not abstained_correctly:
                failures.append("unanswerable_not_abstained")

        citation_pages = {
            page
            for citation in result.citations
            for page in citation.page_numbers
        }
        citation_correct: bool | None = None
        if case.answerable:
            expected_pages = set(case.relevant_pages)
            citation_true_positive += len(citation_pages & expected_pages)
            citation_count += len(citation_pages)
            citation_expected_count += len(expected_pages)
            citation_correct = bool(citation_pages) and citation_pages.issubset(
                expected_pages
            )
            if not citation_correct:
                failures.append("citation_pages_incorrect_or_missing")

        record = EvaluationRecord(
            case_id=case.id,
            answerable=case.answerable,
            retrieved_pages=tuple(sorted(retrieved_pages)),
            retrieval_recall_at_k=retrieval_recall,
            answer=result.answer,
            status=result.status,
            answer_correct=answer_correct,
            evidence_terms_found=evidence_terms_found,
            citation_pages=tuple(sorted(citation_pages)),
            citation_pages_correct=citation_correct,
            abstained_correctly=abstained_correctly,
            failures=tuple(failures),
        )
        records.append(record)
        if failures:
            failure_details.append(
                {
                    "case_id": case.id,
                    "failures": failures,
                    "status": result.status,
                    "retrieved_pages": sorted(retrieved_pages),
                    "citation_pages": sorted(citation_pages),
                }
            )

    metrics = EvaluationMetrics(
        case_count=len(cases),
        manually_verified_case_count=sum(case.manually_verified for case in cases),
        retrieval_recall_at_k=(
            sum(recall_scores) / len(recall_scores) if recall_scores else None
        ),
        answer_correctness_rate=(
            sum(correctness_scores) / len(correctness_scores)
            if correctness_scores
            else None
        ),
        retrieved_evidence_term_rate=(
            sum(evidence_scores) / len(evidence_scores) if evidence_scores else None
        ),
        citation_page_precision=(
            citation_true_positive / citation_count if citation_count else None
        ),
        citation_page_recall=(
            citation_true_positive / citation_expected_count
            if citation_expected_count
            else None
        ),
        unanswerable_abstention_rate=(
            sum(abstention_scores) / len(abstention_scores)
            if abstention_scores
            else None
        ),
        failures=tuple(failure_details),
    )
    return EvaluationReport(metrics=metrics, records=tuple(records))


def _write_fixture_pdf(pages: list[dict[str, object]], path: Path) -> None:
    document = fitz.open()
    for page_data in pages:
        page = document.new_page()
        remaining_height = page.insert_textbox(
            fitz.Rect(48, 48, 548, 744),
            str(page_data["text"]),
            fontsize=10,
        )
        if remaining_height < 0:
            document.close()
            raise ValueError(
                f"Evaluation fixture text does not fit on page "
                f"{page_data['page_number']}."
            )
    document.save(path)
    document.close()


def run_local_evaluation(dataset_path: Path, output_path: Path) -> EvaluationReport:
    """Run the fixture against configured local embeddings, ChromaDB, and Ollama."""
    cases, pages = load_dataset(dataset_path)
    with tempfile.TemporaryDirectory(prefix="newspaper-ai-eval-") as directory:
        root = Path(directory)
        pdf_path = root / "evaluation-fixture.pdf"
        _write_fixture_pdf(pages, pdf_path)
        store = SessionVectorStore(
            session_id="manual-evaluation",
            persist_dir=root / "chroma",
        )
        store.index_pdf(pdf_path)
        pipeline = RAGPipeline(store)
        report = evaluate_cases(cases, store, pipeline)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "dataset": str(dataset_path),
                "top_k": settings.retrieval_top_k,
                "metric_interpretation": (
                    "Answer correctness is a deterministic required-term check; "
                    "evidence support is a lexical coverage proxy, not a semantic "
                    "judge or proof of factual entailment."
                ),
                "metrics": asdict(report.metrics),
                "records": [asdict(record) for record in report.records],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/evaluation_dataset.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation_results.json"),
    )
    arguments = parser.parse_args()
    report = run_local_evaluation(arguments.dataset, arguments.output)
    print(json.dumps(asdict(report.metrics), indent=2))
    print(f"Individual results written to {arguments.output}")


if __name__ == "__main__":
    main()
