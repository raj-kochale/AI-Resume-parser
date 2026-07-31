"""Document reader tests."""

from pathlib import Path

import pytest

from recruiter.adapters.readers import (
    DocxReader,
    default_registry,
    read_resume,
    supported_suffixes,
)
from recruiter.adapters.readers.registry import ReaderRegistry, content_hash
from recruiter.domain.errors import ExtractionError, UnsupportedFileTypeError


def test_supported_suffixes():
    assert set(supported_suffixes()) == {".pdf", ".docx"}


def test_docx_reader_extracts_paragraphs(docx_file: Path):
    text = DocxReader().read(docx_file)
    assert "Jane Doe" in text
    assert "Senior Engineer" in text


def test_docx_reader_extracts_table_cells(docx_file: Path):
    """Resumes routinely hide the skills section in a table."""
    text = DocxReader().read(docx_file)
    assert "Python, Kubernetes" in text


def test_unsupported_suffix_raises(unsupported_file: Path):
    with pytest.raises(UnsupportedFileTypeError):
        read_resume(unsupported_file)


def test_unsupported_suffix_is_still_a_value_error(unsupported_file: Path):
    """The original raised ValueError; callers written against that must work."""
    with pytest.raises(ValueError, match="Unsupported file format: .txt"):
        read_resume(unsupported_file)


def test_missing_file_raises_extraction_error(tmp_path: Path):
    with pytest.raises(ExtractionError):
        DocxReader().read(tmp_path / "nope.docx")


def test_empty_docx_raises_rather_than_returning_blank(tmp_path: Path):
    """Silently returning '' meant paying a model to reason about nothing."""
    from docx import Document

    path = tmp_path / "empty.docx"
    Document().save(path)
    with pytest.raises(ExtractionError, match="chars"):
        DocxReader().read(path)


def test_registry_dispatch_is_case_insensitive(docx_file: Path):
    upper = docx_file.with_suffix(".DOCX")
    docx_file.rename(upper)
    assert "Jane Doe" in default_registry.read(upper)


def test_registry_is_open_for_extension():
    """Adding a format must not require editing the dispatcher."""

    class TxtReader:
        suffixes = (".txt",)

        def read(self, path: Path) -> str:
            return path.read_text(encoding="utf-8")

    registry = ReaderRegistry()
    registry.register(TxtReader())
    assert registry.supported_suffixes() == (".txt",)


def test_content_hash_is_stable_and_distinct(docx_file: Path, tmp_path: Path):
    """This is the cache key; a wrong hash means wrong cached scores."""
    first = content_hash(docx_file)
    assert first == content_hash(docx_file)
    assert len(first) == 64

    other = tmp_path / "other.txt"
    other.write_text("different", encoding="utf-8")
    assert content_hash(other) != first
