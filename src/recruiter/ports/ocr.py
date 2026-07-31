"""Port for optical character recognition.

Narrow on purpose: given a PDF path, return whatever text can be recovered from
its rendered pages. Nothing about the engine, the rasteriser or the model leaks
through, so the reader can be tested with a fake and the engine swapped later
(Tesseract, a cloud OCR API) without touching callers.
"""

from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class OcrEngine(Protocol):
    """Recovers text from a PDF that has no usable text layer."""

    name: str

    def read_pdf(self, path: Path, max_pages: int) -> str:
        """Rasterise up to `max_pages` pages and return recognised text.

        Returns an empty string when nothing is recognised - that is a valid
        outcome for a blank scan, not an error.

        Raises:
            ExtractionError: the engine itself failed (model load, bad file).
        """
        ...
