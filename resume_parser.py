"""DEPRECATED - kept only so existing imports keep working.

Everything that was in this file now lives in `src/recruiter/`:

    job_description (literal)   ->  data/sample_jd.txt
    jobD, Resume, Experience,   ->  recruiter.domain.models
      MatchResult
    read_pdf / read_docx /      ->  recruiter.adapters.readers
      read_resume
    JD extraction block         ->  recruiter.services.parse_job_description
    parse_resume (was never     ->  recruiter.services.parse_resume
      written; crashed here)
    final_score (returned None) ->  recruiter.services.score_match
    the screening for-loop      ->  recruiter.services.pipeline.screen_resumes
    the print block             ->  recruiter.cli.render

Run the pipeline with:

    uv run recruiter --jd data/sample_jd.txt --resumes resumes

The names below are re-exported so `from resume_parser import read_resume`
still works. New code should import from `recruiter` directly; this module can
be deleted once nothing references it.
"""

import warnings
from pathlib import Path

from recruiter.adapters.readers import read_resume
from recruiter.adapters.readers.docx_reader import DocxReader
from recruiter.adapters.readers.pdf_reader import PdfDocumentReader
from recruiter.domain.models import (
    Experience,
    JobDescription,
    MatchResult,
    Resume,
    jobD,
)

__all__ = [
    "Experience",
    "JobDescription",
    "MatchResult",
    "Resume",
    "jobD",
    "read_docx",
    "read_pdf",
    "read_resume",
]

warnings.warn(
    "resume_parser is deprecated; import from the `recruiter` package instead.",
    DeprecationWarning,
    stacklevel=2,
)


def read_pdf(filepath: str | Path) -> str:
    """Deprecated alias for `recruiter.adapters.readers.PdfDocumentReader`."""
    return PdfDocumentReader().read(Path(filepath))


def read_docx(filepath: str | Path) -> str:
    """Deprecated alias for `recruiter.adapters.readers.DocxReader`."""
    return DocxReader().read(Path(filepath))
