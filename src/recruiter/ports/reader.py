"""Port for extracting plain text out of a resume file."""

from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class DocumentReader(Protocol):
    """Reads one family of document formats into plain text.

    Structural typing (Protocol) rather than an ABC: readers are plain
    functions-with-state, and nothing should have to inherit from us to qualify.
    """

    #: File suffixes this reader handles, lowercase, dot-prefixed (".pdf").
    suffixes: tuple[str, ...]

    def read(self, path: Path) -> str:
        """Return the document's text.

        Raises:
            ExtractionError: the file matched but no text could be recovered.
        """
        ...
