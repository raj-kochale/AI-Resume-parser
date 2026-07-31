"""Config and logging tests.

The redaction tests matter more than they look: a single unredacted resume line
in a log ships candidate PII to whatever log store this runs against.
"""

import logging

import pytest

from recruiter.config import ConfigError, Settings
from recruiter.observability.logging import RedactPIIFilter, setup_logging


def test_defaults_are_deterministic():
    settings = Settings(GROQ_API_KEY="k")
    assert settings.llm_temperature == 0.0


def test_model_id_is_pinned_not_floating():
    """A floating alias would silently change every score in the system."""
    settings = Settings(GROQ_API_KEY="k")
    assert settings.llm_model == "llama-3.3-70b-versatile"


def test_missing_key_fails_fast_with_actionable_message():
    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        Settings(GROQ_API_KEY="").groq_key


def test_secret_is_not_exposed_in_repr():
    settings = Settings(GROQ_API_KEY="super-secret-value")
    assert "super-secret-value" not in repr(settings)


@pytest.mark.parametrize("bad", ["-1", "5"])
def test_temperature_out_of_range_rejected(bad):
    with pytest.raises(ValueError, match="temperature"):
        Settings(GROQ_API_KEY="k", RECRUITER_LLM_TEMPERATURE=bad)


def test_zero_rps_rejected():
    with pytest.raises(ValueError, match="requests_per_second"):
        Settings(GROQ_API_KEY="k", RECRUITER_LLM_RPS="0")


def _record(message: str) -> logging.LogRecord:
    return logging.LogRecord(
        name="t", level=logging.INFO, pathname="", lineno=0,
        msg=message, args=(), exc_info=None,
    )


def test_email_is_redacted():
    record = _record("candidate email is jane.doe@example.com ok")
    RedactPIIFilter().filter(record)
    assert "jane.doe@example.com" not in record.getMessage()
    assert "[EMAIL]" in record.getMessage()


def test_phone_is_redacted():
    record = _record("reach them on +91 98765 43210 today")
    RedactPIIFilter().filter(record)
    assert "98765" not in record.getMessage()
    assert "[PHONE]" in record.getMessage()


def test_ordinary_message_is_untouched():
    record = _record("screening.done ok=4 failed=0")
    RedactPIIFilter().filter(record)
    assert record.getMessage() == "screening.done ok=4 failed=0"


def test_setup_logging_installs_the_redaction_filter():
    setup_logging("INFO")
    handler = logging.getLogger().handlers[0]
    assert any(isinstance(f, RedactPIIFilter) for f in handler.filters)


def test_setup_logging_is_idempotent():
    setup_logging("INFO")
    setup_logging("INFO")
    assert len(logging.getLogger().handlers) == 1
