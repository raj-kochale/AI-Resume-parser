"""PDF text extraction. Logic preserved from the original `read_pdf`."""

import logging
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from recruiter.domain.errors import ExtractionError
from recruiter.ports.ocr import OcrEngine

logger = logging.getLogger(__name__)

#: Below this many characters per page the extraction is almost certainly a
#: scanned image rather than real text. We surface it instead of shipping an
#: empty prompt to a paid model.
MIN_CHARS_PER_PAGE = 30

#: Page ceiling for the OCR fallback. OCR costs seconds per page; a resume
#: needing more than this is not the case worth optimising for.
OCR_MAX_PAGES = 10


class PdfDocumentReader:
    """Extracts text from PDFs via pypdf, optionally falling back to OCR.

    Extraction loop is byte-for-byte the original behaviour: iterate pages,
    skip pages whose `extract_text()` is falsy, join with newlines.

    `ocr` defaults to None, which is exactly the pre-OCR behaviour - a scanned
    PDF raises `ExtractionError`. When an engine is supplied it is used *only*
    after the text layer has already proved unusable, so a normal text PDF
    never pays the OCR cost.
    """

    suffixes: tuple[str, ...] = (".pdf",)

    def __init__(self, ocr: OcrEngine | None = None) -> None:
        self._ocr = ocr

    def read(self, path: Path) -> str:
        try:
            reader = PdfReader(path)
            pages = reader.pages
        except (PdfReadError, OSError, ValueError) as exc:
            raise ExtractionError(f"Could not open PDF {path.name}: {exc}") from exc

        parts: list[str] = []
        for index, page in enumerate(pages):
            try:
                page_text = page.extract_text()
            except Exception as exc:  # pypdf raises assorted types per-page
                # One bad page must not lose the other nine.
                logger.warning(
                    "pdf.page_extract_failed", extra={"file": path.name, "page": index}
                )
                logger.debug("page error detail: %s", exc)
                continue
            if page_text:
                parts.append(page_text)

        text = "\n".join(parts)
        if parts:
            text += "\n"  # original appended "\n" after every page

        # New, deliberate: the original returned "" here and the caller then paid
        # a model to reason about nothing. Failing loudly is cheaper.
        #
        # Density is measured over pages that actually produced text, not over
        # the whole document. Scaling by total page count would flag a resume
        # with a legitimately blank trailing page as a scan.
        if not parts:
            return self._fallback(
                path,
                f"{path.name}: no extractable text on any of {len(pages)} page(s) "
                "- likely a scanned PDF needing OCR.",
            )
        if len(text.strip()) < MIN_CHARS_PER_PAGE * len(parts):
            return self._fallback(
                path,
                f"{path.name}: extracted only {len(text.strip())} chars from "
                f"{len(parts)} text-bearing page(s) - likely a scanned PDF "
                "needing OCR.",
            )
        return text

    def _fallback(self, path: Path, reason: str) -> str:
        """OCR the document, or re-raise the original diagnosis.

        Reached only once the text layer has been judged unusable, so this is
        the last chance to recover the file rather than an optimisation.
        """
        if self._ocr is None:
            raise ExtractionError(reason)

        logger.info("pdf.ocr_fallback file=%s engine=%s", path.name, self._ocr.name)
        text = self._ocr.read_pdf(path, OCR_MAX_PAGES)

        if len(text.strip()) < MIN_CHARS_PER_PAGE:
            # OCR ran and still found nothing - a blank or unreadable scan.
            # Report that, not the pre-OCR guess.
            raise ExtractionError(
                f"{path.name}: OCR recovered only {len(text.strip())} chars "
                "- the scan is blank or unreadable."
            )
        logger.info("pdf.ocr_recovered file=%s chars=%d", path.name, len(text))
        return text
