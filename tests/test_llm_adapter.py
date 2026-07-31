"""LLM adapter tests. No network: a fake Groq client is injected."""

import time
import types

import pytest
from pydantic import BaseModel

from recruiter.adapters.llm import GroqProvider, TokenBucket
from recruiter.domain.errors import LLMError, ValidationRetryExhausted

#: Realistic stand-ins. Both mention JSON because Groq's json_object mode
#: rejects requests whose messages never say the word - the same reason the
#: real prompts say it.
SYSTEM_PROMPT = "Return only valid JSON matching the requested shape."
USER_PROMPT = "Extract the fields and reply in JSON."


class Toy(BaseModel):
    name: str
    count: int


def _response(content: str):
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=content))],
        usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


class FakeGroqClient:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[dict] = []
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return _response(self.replies.pop(0))


def test_happy_path_returns_parsed_model(settings):
    client = FakeGroqClient(['{"name": "ok", "count": 3}'])
    provider = GroqProvider(settings=settings, client=client)
    result, usage = provider.complete_json(
        system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT, response_model=Toy
    )
    assert result == Toy(name="ok", count=3)
    assert usage.attempts == 1
    assert usage.total_tokens == 15


def test_temperature_is_zero_for_reproducibility(settings):
    """Hiring scores must not change between identical runs."""
    client = FakeGroqClient(['{"name": "a", "count": 1}'])
    GroqProvider(settings=settings, client=client).complete_json(
        system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT, response_model=Toy
    )
    assert client.calls[0]["temperature"] == 0.0


def test_json_mode_is_requested(settings):
    client = FakeGroqClient(['{"name": "a", "count": 1}'])
    GroqProvider(settings=settings, client=client).complete_json(
        system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT, response_model=Toy
    )
    assert client.calls[0]["response_format"] == {"type": "json_object"}


def test_max_output_tokens_is_capped(settings):
    """Cost/latency safety net: an unbounded completion has no upper cost."""
    client = FakeGroqClient(['{"name": "a", "count": 1}'])
    GroqProvider(settings=settings, client=client).complete_json(
        system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT, response_model=Toy
    )
    assert client.calls[0]["max_tokens"] == settings.llm_max_output_tokens


def test_repair_loop_recovers_from_schema_violation(settings):
    client = FakeGroqClient(['{"name": "bad"}', '{"name": "fixed", "count": 7}'])
    provider = GroqProvider(settings=settings, client=client)
    result, usage = provider.complete_json(
        system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT, response_model=Toy
    )
    assert result.count == 7
    assert usage.attempts == 2


def test_repair_loop_feeds_the_error_back(settings):
    client = FakeGroqClient(['{"name": "bad"}', '{"name": "fixed", "count": 7}'])
    GroqProvider(settings=settings, client=client).complete_json(
        system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT, response_model=Toy
    )
    followup = client.calls[1]["messages"][-1]["content"]
    assert "failed validation" in followup


def test_exhaustion_raises_and_keeps_last_response(settings):
    client = FakeGroqClient(["{}", "{}", "{}"])
    provider = GroqProvider(settings=settings, client=client)
    with pytest.raises(ValidationRetryExhausted) as excinfo:
        provider.complete_json(
            system_prompt=SYSTEM_PROMPT, user_prompt=USER_PROMPT, response_model=Toy
        )
    assert excinfo.value.last_raw_response == "{}"


def test_prompt_without_the_word_json_fails_fast(settings):
    """Groq rejects json_object mode unless the messages mention JSON.

    Catching it here names the real cause; letting it through produces a
    non-retryable provider 400 that points at the API instead of the prompt.
    """
    client = FakeGroqClient(['{"name": "a", "count": 1}'])
    with pytest.raises(LLMError, match="requires the word 'json'"):
        GroqProvider(settings=settings, client=client).complete_json(
            system_prompt="Extract the fields.",
            user_prompt="Here is the text.",
            response_model=Toy,
        )
    assert client.calls == [], "must not spend a call that is certain to 400"


def test_json_check_is_case_insensitive(settings):
    client = FakeGroqClient(['{"name": "a", "count": 1}'])
    result, _ = GroqProvider(settings=settings, client=client).complete_json(
        system_prompt="Reply in JSON.",
        user_prompt="go",
        response_model=Toy,
    )
    assert result.name == "a"


def test_token_bucket_paces_by_default():
    """Default burst of 1 - no thundering herd on startup."""
    bucket = TokenBucket(rate_per_second=20)
    start = time.monotonic()
    for _ in range(5):
        bucket.acquire()
    elapsed = time.monotonic() - start
    assert 0.15 < elapsed < 0.45, elapsed


def test_token_bucket_allows_explicit_burst():
    bucket = TokenBucket(rate_per_second=20, capacity=5)
    start = time.monotonic()
    for _ in range(5):
        bucket.acquire()
    assert time.monotonic() - start < 0.1


def test_token_bucket_rejects_bad_rate():
    with pytest.raises(ValueError):
        TokenBucket(rate_per_second=0)


@pytest.mark.parametrize(
    "raw",
    ['```json\n{"a": 1}\n```', '{"a": 1}', 'noise {"a": 1} trailing'],
)
def test_parse_json_object_salvages_wrapped_json(raw):
    from recruiter.adapters.llm.groq_provider import parse_json_object

    assert parse_json_object(raw) == {"a": 1}
