"""PDF validation and page-aware text extraction."""

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import fitz

from src.config import settings

PathLike = Union[str, Path]


class PDFProcessingError(Exception):
    """Base error for a PDF that cannot be processed."""


class InvalidPDFError(PDFProcessingError):
    """Raised when a path does not refer to a valid PDF."""


class EncryptedPDFError(PDFProcessingError):
    """Raised when a PDF requires a password."""


class PDFTooLargeError(PDFProcessingError):
    """Raised when a PDF exceeds a configured processing limit."""


class EmptyPDFError(PDFProcessingError):
    """Raised when a PDF has no pages or extractable text."""


class PDFUnreadableError(PDFProcessingError):
    """Raised when a PDF cannot be read from its path."""


class PDFExtractionError(PDFProcessingError):
    """Raised when text extraction fails on a PDF page."""


@dataclass(frozen=True)
class PDFMetadata:
    path: Path
    size_bytes: int
    page_count: int


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int
    text: str


def validate_pdf(
    path: PathLike,
    max_upload_size_mb: int = settings.max_upload_size_mb,
    max_pdf_pages: int = settings.max_pdf_pages,
) -> PDFMetadata:
    """Validate a PDF's path, size, encryption, and page count."""
    pdf_path = Path(path)
    if pdf_path.suffix.lower() != ".pdf":
        raise InvalidPDFError("The uploaded file must have a .pdf extension.")
    if not pdf_path.exists() or not pdf_path.is_file():
        raise PDFUnreadableError("The PDF file does not exist or is not a file.")

    try:
        size_bytes = pdf_path.stat().st_size
    except OSError as exc:
        raise PDFUnreadableError("The PDF file cannot be read.") from exc

    if size_bytes == 0:
        raise EmptyPDFError("The PDF file is empty.")
    if size_bytes > max_upload_size_mb * 1024 * 1024:
        raise PDFTooLargeError(
            f"The PDF exceeds the {max_upload_size_mb} MB upload limit."
        )

    try:
        document = fitz.open(str(pdf_path))
    except (fitz.FileDataError, fitz.EmptyFileError) as exc:
        raise InvalidPDFError("The file is not a readable PDF.") from exc
    except (OSError, PermissionError) as exc:
        raise PDFUnreadableError("The PDF file cannot be read.") from exc
    except RuntimeError as exc:
        raise InvalidPDFError("The file is not a readable PDF.") from exc

    with document:
        if not document.is_pdf:
            raise InvalidPDFError("The uploaded file is not a PDF.")
        if document.is_encrypted:
            raise EncryptedPDFError("Password-protected PDFs are not supported.")
        page_count = document.page_count

    if page_count == 0:
        raise EmptyPDFError("The PDF contains no pages.")
    if page_count > max_pdf_pages:
        raise PDFTooLargeError(
            f"The PDF has {page_count} pages; the page limit is {max_pdf_pages}."
        )

    return PDFMetadata(
        path=pdf_path.resolve(),
        size_bytes=size_bytes,
        page_count=page_count,
    )


def extract_pdf_pages(
    path: PathLike,
    max_upload_size_mb: int = settings.max_upload_size_mb,
    max_pdf_pages: int = settings.max_pdf_pages,
) -> list[ExtractedPage]:
    """Extract text from a validated PDF, preserving one-based page numbers."""
    metadata = validate_pdf(path, max_upload_size_mb, max_pdf_pages)
    try:
        document = fitz.open(str(metadata.path))
    except (OSError, PermissionError) as exc:
        raise PDFUnreadableError("The PDF file cannot be read.") from exc
    except (fitz.FileDataError, fitz.EmptyFileError, RuntimeError) as exc:
        raise InvalidPDFError("The file is not a readable PDF.") from exc

    pages: list[ExtractedPage] = []
    with document:
        for index in range(metadata.page_count):
            try:
                text = document.load_page(index).get_text("text").strip()
            except (RuntimeError, ValueError) as exc:
                raise PDFExtractionError(
                    f"Text extraction failed on PDF page {index + 1}."
                ) from exc
            pages.append(ExtractedPage(page_number=index + 1, text=text))

    if not any(page.text for page in pages):
        raise EmptyPDFError("The PDF contains no extractable text.")
    return pages
