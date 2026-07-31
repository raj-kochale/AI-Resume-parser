"""Domain exception hierarchy.

One root exception lets callers catch everything from this package without
resorting to bare `except Exception`, which is what makes per-resume failure
isolation possible in the pipeline.
"""


class RecruiterError(Exception):
    """Base class for all errors raised by this package."""


class UnsupportedFileTypeError(RecruiterError, ValueError):
    """Raised when a resume file has no registered reader.

    Also subclasses `ValueError` on purpose: the original code raised
    `ValueError(f"Unsupported file format: {ext}")`, so any caller written
    against that (`except ValueError`) keeps working unchanged.
    """


class ExtractionError(RecruiterError):
    """Raised when a file is a supported type but text extraction failed."""


class LLMError(RecruiterError):
    """Raised when an LLM provider call fails after exhausting retries."""


class EmbeddingError(RecruiterError):
    """Raised when an embedding provider call fails after exhausting retries.

    Separate from `LLMError` because callers treat it differently: semantic
    matching is an optional enhancement, so a failure here degrades to plain
    string matching rather than failing the candidate.
    """


class ValidationRetryExhausted(RecruiterError):
    """Raised when the model kept returning JSON that fails schema validation.

    Carries the last raw response so the failure can be inspected without
    re-running (and re-paying for) the call.
    """

    def __init__(self, message: str, last_raw_response: str | None = None) -> None:
        super().__init__(message)
        self.last_raw_response = last_raw_response
