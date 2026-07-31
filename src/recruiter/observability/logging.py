"""Logging setup with PII redaction.

The redaction filter is not optional politeness. Resume text, candidate emails
and phone numbers pass through this process constantly, and a single
`logger.debug(resume_text)` added during an incident would push candidate PII
into whatever log store this ships to - replicated, indexed, and retained.

Enforcing it at the handler means it cannot be forgotten at a call site.
"""

import logging
import re
import sys

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")

#: Verbose third-party loggers. httpx logs a line per request at INFO, which at
#: batch volume drowns everything else.
_NOISY = ("httpx", "httpcore", "urllib3", "groq._base_client")


class RedactPIIFilter(logging.Filter):
    """Masks emails and phone numbers in any log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # a broken format string must not kill the process
            return True
        redacted = _PHONE.sub("[PHONE]", _EMAIL.sub("[EMAIL]", message))
        if redacted != message:
            record.msg = redacted
            record.args = ()
        return True


def setup_logging(level: str = "INFO", *, quiet_third_party: bool = True) -> None:
    """Configure root logging. Safe to call more than once."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)-7s %(name)-38s %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    handler.addFilter(RedactPIIFilter())

    root.addHandler(handler)
    root.setLevel(level.upper())

    if quiet_third_party:
        for name in _NOISY:
            logging.getLogger(name).setLevel(logging.WARNING)
