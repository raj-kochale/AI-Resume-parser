"""PDF reader tests.

Text-bearing PDFs are awkward to synthesise without a rendering dependency, so
the happy path and the per-page resilience path use a stubbed `PdfReader`. The
failure paths use genuinely malformed and genuinely blank files, because those
are the cases where real behaviour matters and stubbing would prove nothing.
"""

from pathlib import Path

import pytest
from pypdf import PdfWriter

from recruiter.adapters.readers import pdf_reader as pdf_module
from recruiter.adapters.readers.pdf_reader import PdfDocumentReader
from recruiter.domain.errors import ExtractionError


class _StubPage:
    def __init__(self, text: str | None, explode: bool = False) -> None:
        self._text = text
        self._explode = explode

    def extract_text(self) -> str | None:
        if self._explode:
            raise RuntimeError("corrupt page object")
        return self._text


def _stub_reader(monkeypatch, pages: list[_StubPage]) -> None:
    class StubPdfReader:
        def __init__(self, *_args, **_kwargs) -> None:
            self.pages = pages

    monkeypatch.setattr(pdf_module, "PdfReader", StubPdfReader)


@pytest.fixture
def blank_pdf(tmp_path: Path) -> Path:
    """A structurally valid PDF with no extractable text - i.e. a scan."""
    path = tmp_path / "scanned.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with path.open("wb") as handle:
        writer.write(handle)
    return path


def test_extracts_and_joins_pages(monkeypatch, tmp_path: Path):
    _stub_reader(
        monkeypatch,
        [
            _StubPage("Jane Doe, Python engineer with several years of work"),
            _StubPage("Second page listing more relevant technical skills"),
        ],
    )
    text = PdfDocumentReader().read(tmp_path / "x.pdf")
    assert "Jane Doe" in text
    assert "Second page" in text
    assert text.endswith("\n")


def test_skips_pages_with_no_text(monkeypatch, tmp_path: Path):
    """Preserved from the original: falsy page text is skipped, not appended."""
    _stub_reader(
        monkeypatch,
        [
            _StubPage("Real content here about an engineer and their skills"),
            _StubPage(None),
            _StubPage(""),
        ],
    )
    text = PdfDocumentReader().read(tmp_path / "x.pdf")
    assert text.count("\n") == 1


def test_one_corrupt_page_does_not_lose_the_others(monkeypatch, tmp_path: Path):
    """A single unreadable page must not discard a readable resume."""
    _stub_reader(
        monkeypatch,
        [
            _StubPage("Readable first page with plenty of candidate detail"),
            _StubPage(None, explode=True),
            _StubPage("Readable third page with additional detail as well"),
        ],
    )
    text = PdfDocumentReader().read(tmp_path / "x.pdf")
    assert "first page" in text
    assert "third page" in text


def test_scanned_pdf_raises_rather_than_returning_blank(blank_pdf: Path):
    """Silently returning '' meant paying a model to reason about nothing."""
    with pytest.raises(ExtractionError, match="OCR"):
        PdfDocumentReader().read(blank_pdf)


def test_corrupt_file_raises_extraction_error(tmp_path: Path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"this is definitely not a PDF")
    with pytest.raises(ExtractionError, match="Could not open PDF"):
        PdfDocumentReader().read(path)


def test_missing_file_raises_extraction_error(tmp_path: Path):
    with pytest.raises(ExtractionError):
        PdfDocumentReader().read(tmp_path / "absent.pdf")


def test_suffixes_declared():
    assert PdfDocumentReader().suffixes == (".pdf",)
