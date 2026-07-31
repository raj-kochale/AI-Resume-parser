"""Suffix -> reader dispatch.

The original `read_resume` used an if/elif chain. A registry does the same job
but is open for extension and closed for modification: adding .txt or .rtf is a
`register()` call, not an edit to a growing conditional.
"""

import hashlib
from pathlib import Path

from recruiter.adapters.readers.docx_reader import DocxReader
from recruiter.adapters.readers.pdf_reader import PdfDocumentReader
from recruiter.domain.errors import UnsupportedFileTypeError
from recruiter.ports.reader import DocumentReader


class ReaderRegistry:
    """Maps a file suffix to the reader that handles it."""

    def __init__(self) -> None:
        self._by_suffix: dict[str, DocumentReader] = {}

    def register(self, reader: DocumentReader) -> None:
        for suffix in reader.suffixes:
            self._by_suffix[suffix.lower()] = reader

    def supported_suffixes(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_suffix))

    def reader_for(self, path: Path) -> DocumentReader:
        reader = self._by_suffix.get(path.suffix.lower())
        if reader is None:
            raise UnsupportedFileTypeError(
                f"Unsupported file format: {path.suffix.lower()}"
            )
        return reader

    def read(self, path: Path | str) -> str:
        """Extract text from `path`, dispatching on its suffix."""
        resolved = Path(path)
        return self.reader_for(resolved).read(resolved)


def build_registry(ocr: object | None = None) -> ReaderRegistry:
    """Build a registry, optionally with an OCR fallback for scanned PDFs.

    `ocr=None` produces exactly the default reader set.
    """
    registry = ReaderRegistry()
    registry.register(PdfDocumentReader(ocr=ocr))
    registry.register(DocxReader())
    return registry


#: Process-wide default, no OCR. Readers are stateless, so sharing one instance
#: is safe. Callers that want OCR build their own via `build_registry`.
default_registry = build_registry()


def read_resume(filepath: Path | str) -> str:
    """Extract text from a resume file.

    Drop-in replacement for the original module-level `read_resume`, including
    the `ValueError` raised on an unknown suffix (`UnsupportedFileTypeError`
    subclasses `ValueError`).
    """
    return default_registry.read(filepath)


def supported_suffixes() -> tuple[str, ...]:
    return default_registry.supported_suffixes()


def content_hash(filepath: Path | str) -> str:
    """SHA-256 of the file's bytes.

    This is the cache key the architecture doc identified as the single highest
    -value optimisation: the same resume re-uploaded, or re-screened against a
    second job, must never be parsed by a model twice. Nothing consumes this
    yet - it is here so the caching layer has a stable primitive to build on.
    """
    digest = hashlib.sha256()
    with Path(filepath).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()
