"""Groq implementation of `LLMProvider`.

Keeps the original call shape - system + user message, `response_format=
{"type": "json_object"}` - and adds the three things that separate a script
from a service: transport retry, schema repair, and usage accounting.
"""

import json
import logging
import time
from typing import Any

from groq import APIConnectionError, APIStatusError, Groq, RateLimitError
from pydantic import ValidationError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from recruiter.config import Settings, get_settings
from recruiter.domain.errors import LLMError, ValidationRetryExhausted
from recruiter.ports.llm import LLMProvider, LLMUsage, ModelT
from recruiter.adapters.llm.rate_limit import TokenBucket

logger = logging.getLogger(__name__)

#: Errors worth retrying. A 400 (bad request) is not - retrying a malformed
#: request just burns quota to get the same answer.
_TRANSIENT = (RateLimitError, APIConnectionError)


class GroqProvider(LLMProvider):
    """Structured JSON completion backed by Groq."""

    name = "groq"

    def __init__(
        self,
        settings: Settings | None = None,
        client: Any | None = None,
        bucket: TokenBucket | None = None,
    ) -> None:
        # Injected rather than constructed at import time, so tests can pass a
        # fake client and never touch the network.
        self._settings = settings or get_settings()
        self._client = client or Groq(
            api_key=self._settings.groq_key,
            timeout=self._settings.llm_timeout_seconds,
        )
        self._bucket = bucket or TokenBucket(self._settings.llm_requests_per_second)

    # -- public ------------------------------------------------------------

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[ModelT],
    ) -> tuple[ModelT, LLMUsage]:
        started = time.monotonic()
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        usage = LLMUsage(provider=self.name, model=self._settings.llm_model)
        last_raw: str | None = None

        # Repair loop: on a schema violation, hand the validation error back to
        # the model and let it correct itself. One extra cheap call recovers
        # most structured-output failures; the alternative is losing the whole
        # resume over a missing bracket.
        for attempt in range(1, self._settings.llm_max_retries + 1):
            usage.attempts = attempt
            raw, call_usage = self._call(messages)
            last_raw = raw
            usage.prompt_tokens += call_usage[0]
            usage.completion_tokens += call_usage[1]

            try:
                parsed = response_model.model_validate_json(raw)
            except ValidationError as exc:
                logger.warning(
                    "llm.schema_violation attempt=%s model=%s errors=%s",
                    attempt,
                    response_model.__name__,
                    exc.error_count(),
                )
                if attempt == self._settings.llm_max_retries:
                    break
                messages.extend(
                    [
                        {"role": "assistant", "content": raw},
                        {
                            "role": "user",
                            "content": (
                                "That JSON failed validation with these errors:\n"
                                f"{exc.errors(include_url=False)}\n\n"
                                "Return corrected JSON only. No prose, no schema."
                            ),
                        },
                    ]
                )
                continue

            usage.latency_ms = (time.monotonic() - started) * 1000
            logger.info(
                "llm.ok model=%s tokens_in=%s tokens_out=%s attempts=%s latency_ms=%.0f",
                usage.model,
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.attempts,
                usage.latency_ms,
            )
            return parsed, usage

        raise ValidationRetryExhausted(
            f"{response_model.__name__} never validated after "
            f"{self._settings.llm_max_retries} attempts.",
            last_raw_response=last_raw,
        )

    # -- internals ---------------------------------------------------------

    @retry(
        retry=retry_if_exception_type(_TRANSIENT),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=1, max=30),
        reraise=True,
    )
    def _call(self, messages: list[dict[str, str]]) -> tuple[str, tuple[int, int]]:
        """One provider round-trip. Retries transport failures only."""
        self._bucket.acquire()
        try:
            response = self._client.chat.completions.create(
                model=self._settings.llm_model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=self._settings.llm_temperature,
                max_tokens=self._settings.llm_max_output_tokens,
            )
        except APIStatusError as exc:
            raise LLMError(f"Groq returned {exc.status_code}: {exc.message}") from exc

        content = response.choices[0].message.content or ""
        raw_usage = getattr(response, "usage", None)
        tokens = (
            getattr(raw_usage, "prompt_tokens", 0) or 0,
            getattr(raw_usage, "completion_tokens", 0) or 0,
        )
        return content, tokens


def parse_json_object(raw: str) -> dict[str, Any]:
    """Lenient JSON object extraction.

    Some models wrap JSON in ```json fences despite being told not to. Kept
    separate from the provider so it can be unit-tested on captured failures.
    """
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in response")
    return json.loads(text[start : end + 1])
