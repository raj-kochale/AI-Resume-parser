"""RapidOCR implementation of `OcrEngine`.

Chosen over the alternatives for deployment reasons, not accuracy:

  - Tesseract (pytesseract) needs a system binary installed out-of-band. It is
    not present on this machine and would not be present in a container without
    extra image work.
  - EasyOCR/PaddleOCR pull PyTorch - hundreds of megabytes, and wheel
    availability on Python 3.14 is not guaranteed.
  - RapidOCR runs on ONNX Runtime: pip-installable, no system dependency, no
    torch, and works offline once the model is cached.

Rasterisation is pypdfium2 for the same reason - a wheel, not a binding to a
separately installed library.

OCR is a *fallback*, never the default path. It only runs when a PDF's text
layer is missing or unusably thin, so a normal text PDF pays nothing.
"""

import logging
from pathlib import Path

from recruiter.domain.errors import ExtractionError

logger = logging.getLogger(__name__)


class RapidOcrEngine:
    """Rasterises PDF pages and recognises text with RapidOCR."""

    name = "rapidocr"

    def __init__(self, scale: float = 2.0) -> None:
        #: Render scale. 2.0 is ~150 DPI equivalent - enough for body text
        #: without the memory cost of a full 300 DPI bitmap per page.
        self._scale = scale
        # Model init is seconds and allocates real memory, so it is deferred
        # until a scanned PDF actually turns up. Most runs never touch it.
        self._engine = None

    def _ensure_engine(self):
        if self._engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
            except ImportError as exc:  # pragma: no cover - dependency declared
                raise ExtractionError(
                    "OCR requested but rapidocr-onnxruntime is not installed; "
                    "run `uv sync`."
                ) from exc
            logger.info("ocr.engine_loading engine=%s", self.name)
            self._engine = RapidOCR()
        return self._engine

    def read_pdf(self, path: Path, max_pages: int = 10) -> str:
        try:
            import numpy as np
            import pypdfium2 as pdfium
        except ImportError as exc:  # pragma: no cover - dependency declared
            raise ExtractionError(f"OCR dependencies missing: {exc}") from exc

        engine = self._ensure_engine()

        try:
            document = pdfium.PdfDocument(str(path))
        except Exception as exc:
            raise ExtractionError(f"OCR could not open {path.name}: {exc}") from exc

        parts: list[str] = []
        try:
            # Bounded on purpose: OCR is seconds per page, and a resume that
            # needs more than this is not the case worth optimising for.
            page_count = min(len(document), max_pages)
            for index in range(page_count):
                page_text = self._read_page(document, index, engine, np)
                if page_text:
                    parts.append(page_text)
        finally:
            document.close()

        text = "\n".join(parts)
        logger.info(
            "ocr.done file=%s pages=%d chars=%d", path.name, len(parts), len(text)
        )
        return text

    def _read_page(self, document, index: int, engine, np) -> str:
        try:
            bitmap = document[index].render(scale=self._scale)
            array = np.asarray(bitmap.to_pil())
        except Exception:
            # One unrenderable page must not lose the rest of the document.
            logger.warning("ocr.page_render_failed page=%d", index)
            return ""

        try:
            result, _ = engine(array)
        except Exception as exc:
            logger.warning("ocr.page_recognise_failed page=%d error=%s", index, exc)
            return ""

        if not result:
            return ""
        # RapidOCR returns (box, text, confidence) per detected line.
        return "\n".join(line[1] for line in result)
