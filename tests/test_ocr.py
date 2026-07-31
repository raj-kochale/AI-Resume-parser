"""OCR fallback tests.

Split deliberately:

  - Wiring tests use a fake engine. They are fast, deterministic, and assert the
    property that actually matters - OCR runs *only* when the text layer failed.
  - One end-to-end test drives the real engine over a genuinely scanned PDF
    (an image-only page with no text layer at all) and is marked `slow`, since
    it loads an ONNX model.
"""

from pathlib import Path

import pytest

from recruiter.adapters.readers import build_registry
from recruiter.adapters.readers.pdf_reader import PdfDocumentReader
from recruiter.domain.errors import ExtractionError


class FakeOcr:
    """Returns canned text and records that it was called."""

    name = "fake-ocr"

    def __init__(self, text: str = "") -> None:
        self.text = text
        self.calls: list[Path] = []

    def read_pdf(self, path: Path, max_pages: int) -> str:
        self.calls.append(path)
        return self.text


class ExplodingOcr:
    name = "boom-ocr"

    def read_pdf(self, path: Path, max_pages: int) -> str:
        raise ExtractionError("ocr engine failed to load")


@pytest.fixture
def blank_pdf(tmp_path: Path) -> Path:
    """Structurally valid PDF with no extractable text - i.e. a scan."""
    from pypdf import PdfWriter

    path = tmp_path / "scanned.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with path.open("wb") as handle:
        writer.write(handle)
    return path


@pytest.fixture
def scanned_resume_pdf(tmp_path: Path) -> Path:
    """A real image-only PDF: text rendered to a bitmap, no text layer."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(image)
    lines = [
        "PRIYA SHARMA",
        "Senior Software Engineer",
        "Skills: Python, Kubernetes, React",
        "Experience: 6 years",
    ]
    y = 120
    for line in lines:
        draw.text((100, y), line, fill="black")
        y += 90

    path = tmp_path / "scanned_resume.pdf"
    image.save(path, "PDF", resolution=150.0)
    return path


# --- fallback wiring ------------------------------------------------------


def test_without_ocr_a_scan_still_raises(blank_pdf: Path):
    """Default behaviour is unchanged - OCR is strictly opt-in."""
    with pytest.raises(ExtractionError, match="OCR"):
        PdfDocumentReader().read(blank_pdf)


def test_with_ocr_a_scan_is_recovered(blank_pdf: Path):
    ocr = FakeOcr("PRIYA SHARMA\nSenior Engineer with Python and Kubernetes skills")
    text = PdfDocumentReader(ocr=ocr).read(blank_pdf)
    assert "PRIYA SHARMA" in text
    assert ocr.calls == [blank_pdf]


def test_ocr_is_not_called_for_a_readable_pdf(monkeypatch, tmp_path: Path):
    """The cost guarantee: a normal PDF must never touch the OCR engine."""
    from recruiter.adapters.readers import pdf_reader as module

    class StubPage:
        def extract_text(self) -> str:
            return "A perfectly readable resume with ample real text content."

    class StubReader:
        def __init__(self, *_a, **_kw) -> None:
            self.pages = [StubPage()]

    monkeypatch.setattr(module, "PdfReader", StubReader)

    ocr = FakeOcr("should never be used")
    text = PdfDocumentReader(ocr=ocr).read(tmp_path / "fine.pdf")
    assert "readable resume" in text
    assert ocr.calls == [], "OCR ran on a PDF that did not need it"


def test_ocr_returning_nothing_reports_the_scan_as_unreadable(blank_pdf: Path):
    """Must not report the pre-OCR guess after OCR has actually run."""
    with pytest.raises(ExtractionError, match="blank or unreadable"):
        PdfDocumentReader(ocr=FakeOcr("")).read(blank_pdf)


def test_ocr_engine_failure_surfaces_as_extraction_error(blank_pdf: Path):
    with pytest.raises(ExtractionError, match="ocr engine failed"):
        PdfDocumentReader(ocr=ExplodingOcr()).read(blank_pdf)


def test_build_registry_without_ocr_matches_the_default(blank_pdf: Path):
    with pytest.raises(ExtractionError):
        build_registry().read(blank_pdf)


def test_build_registry_with_ocr_recovers(blank_pdf: Path):
    registry = build_registry(ocr=FakeOcr("Recovered resume text for a candidate"))
    assert "Recovered" in registry.read(blank_pdf)


# --- real engine ----------------------------------------------------------


@pytest.mark.slow
def test_real_ocr_reads_a_genuinely_scanned_resume(scanned_resume_pdf: Path):
    """Proves the whole path on a PDF with a verifiably absent text layer."""
    from pypdf import PdfReader

    from recruiter.adapters.ocr import RapidOcrEngine

    # Precondition: there really is no text to extract normally.
    baseline = PdfReader(str(scanned_resume_pdf)).pages[0].extract_text() or ""
    assert baseline.strip() == "", "fixture is not actually a scan"

    text = PdfDocumentReader(ocr=RapidOcrEngine()).read(scanned_resume_pdf)

    upper = text.upper()
    assert "PRIYA" in upper
    assert "PYTHON" in upper
    assert "KUBERNETES" in upper
