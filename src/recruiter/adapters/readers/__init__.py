"""Document readers, one module per format, plus a dispatch registry."""

from recruiter.adapters.readers.docx_reader import DocxReader
from recruiter.adapters.readers.pdf_reader import PdfDocumentReader
from recruiter.adapters.readers.registry import (
    ReaderRegistry,
    build_registry,
    default_registry,
    read_resume,
    supported_suffixes,
)

__all__ = [
    "DocxReader",
    "PdfDocumentReader",
    "ReaderRegistry",
    "build_registry",
    "default_registry",
    "read_resume",
    "supported_suffixes",
]
