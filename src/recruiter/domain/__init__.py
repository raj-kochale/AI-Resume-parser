"""Domain layer: pure models and business rules.

This package must not import infrastructure (LLM clients, DB, HTTP, filesystem).
Everything here is deterministic and unit-testable without network access.
"""

from recruiter.domain.ats import ATSReport, Deduction, DimensionScore, score_ats
from recruiter.domain.errors import (
    ExtractionError,
    LLMError,
    RecruiterError,
    UnsupportedFileTypeError,
    ValidationRetryExhausted,
)
from recruiter.domain.models import (
    Experience,
    JobDescription,
    MatchResult,
    Resume,
    jobD,
)

__all__ = [
    "ATSReport",
    "Deduction",
    "DimensionScore",
    "Experience",
    "ExtractionError",
    "JobDescription",
    "LLMError",
    "MatchResult",
    "RecruiterError",
    "Resume",
    "UnsupportedFileTypeError",
    "ValidationRetryExhausted",
    "jobD",
    "score_ats",
]
