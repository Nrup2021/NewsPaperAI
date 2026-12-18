"""Tests for PDF validation and page-aware text extraction."""

from pathlib import Path

import fitz
import pytest

from src.config import Settings
from src.pdf_processor import (
    EmptyPDFError,
    EncryptedPDFError,
    ExtractedPage,
    InvalidPDFError,
    PDFTooLargeError,
    PDFUnreadableError,
    extract_pdf_pages,
    validate_pdf,
)


def create_pdf(path: Path, page_texts: list[str]) -> Path:
    document = fitz.open()
    for text in page_texts:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
    document.save(path)
    document.close()
    return path


def test_validate_pdf_returns_metadata(tmp_path: Path) -> None:
    path = create_pdf(tmp_path / "paper.pdf", ["Front page", "Second page"])

    metadata = validate_pdf(path)

    assert metadata.path == path.resolve()
    assert metadata.size_bytes == path.stat().st_size
    assert metadata.page_count == 2


def test_extract_pdf_pages_preserves_one_based_page_numbers(
    tmp_path: Path,
) -> None:
    path = create_pdf(tmp_path / "paper.pdf", ["First article", "", "Third article"])

    pages = extract_pdf_pages(path)

    assert pages == [
        ExtractedPage(page_number=1, text="First article"),
        ExtractedPage(page_number=2, text=""),
        ExtractedPage(page_number=3, text="Third article"),
    ]


def test_rejects_non_pdf_extension(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("not a PDF")

    with pytest.raises(InvalidPDFError, match=r"\.pdf extension"):
        validate_pdf(path)


def test_rejects_invalid_pdf_content(tmp_path: Path) -> None:
    path = tmp_path / "broken.pdf"
    path.write_text("not a PDF")

    with pytest.raises(InvalidPDFError, match="not a readable PDF"):
        validate_pdf(path)


def test_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(PDFUnreadableError, match="does not exist"):
        validate_pdf(tmp_path / "missing.pdf")


def test_rejects_unreadable_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = create_pdf(tmp_path / "paper.pdf", ["Article"])
    original_open = fitz.open

    def raise_permission_error(*args: object, **kwargs: object) -> fitz.Document:
        raise PermissionError("access denied")

    monkeypatch.setattr(fitz, "open", raise_permission_error)
    with pytest.raises(PDFUnreadableError, match="cannot be read"):
        validate_pdf(path)
    monkeypatch.setattr(fitz, "open", original_open)


def test_rejects_zero_byte_pdf(tmp_path: Path) -> None:
    path = tmp_path / "empty.pdf"
    path.touch()

    with pytest.raises(EmptyPDFError, match="file is empty"):
        validate_pdf(path)


def test_rejects_pdf_over_upload_size_limit(tmp_path: Path) -> None:
    path = create_pdf(tmp_path / "paper.pdf", ["Article"])

    with pytest.raises(PDFTooLargeError, match="upload limit"):
        validate_pdf(path, max_upload_size_mb=0)


def test_rejects_pdf_over_page_limit(tmp_path: Path) -> None:
    path = create_pdf(tmp_path / "paper.pdf", ["One", "Two"])

    with pytest.raises(PDFTooLargeError, match="page limit"):
        validate_pdf(path, max_pdf_pages=1)


def test_rejects_password_protected_pdf(tmp_path: Path) -> None:
    path = tmp_path / "encrypted.pdf"
    document = fitz.open()
    document.new_page()
    document.save(
        path,
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner",
        user_pw="password",
    )
    document.close()

    with pytest.raises(EncryptedPDFError, match="Password-protected"):
        validate_pdf(path)


def test_rejects_pdf_without_extractable_text(tmp_path: Path) -> None:
    path = create_pdf(tmp_path / "scanned.pdf", [""])

    with pytest.raises(EmptyPDFError, match="no extractable text"):
        extract_pdf_pages(path)


def test_settings_reject_nonpositive_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEWSPAPER_AI_MAX_PDF_PAGES", "0")

    with pytest.raises(ValueError, match="must be a positive integer"):
        Settings.from_env()
