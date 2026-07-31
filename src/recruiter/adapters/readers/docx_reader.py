"""DOCX text extraction. Logic preserved from the original `read_docx`.

The original correctly walked tables as well as paragraphs - resumes routinely
hide the entire skills section inside a table, and most naive parsers drop it.
That behaviour is kept exactly.
"""

import logging
from pathlib import Path

from docx import Document
from docx.opc.exceptions import PackageNotFoundError

from recruiter.domain.errors import ExtractionError

logger = logging.getLogger(__name__)

MIN_CHARS = 30


class DocxReader:
    """Extracts text from .docx via python-docx."""

    suffixes: tuple[str, ...] = (".docx",)

    def read(self, path: Path) -> str:
        try:
            doc = Document(str(path))
        except (PackageNotFoundError, OSError, ValueError) as exc:
            raise ExtractionError(f"Could not open DOCX {path.name}: {exc}") from exc

        parts: list[str] = [para.text for para in doc.paragraphs]

        # Preserved from original: tables are flattened cell-by-cell.
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    parts.append(cell.text)

        text = "".join(f"{part}\n" for part in parts)

        if len(text.strip()) < MIN_CHARS:
            raise ExtractionError(
                f"{path.name}: extracted only {len(text.strip())} chars - "
                "file may be empty or image-only."
            )
        return text
