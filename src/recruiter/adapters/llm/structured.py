"""Provider-agnostic structured-output loop.

Extracted from `GroqProvider` unchanged when a second provider arrived. The
repair behaviour - feed a validation error back and let the model correct
itself - is the valuable part and has nothing to do with which vendor is
answering, so duplicating it per provider would guarantee the copies drift.

A provider supplies one callable that turns messages into `(raw_text, (in, out))`
and this handles validation, repair and accounting.
"""

import logging
import time
from typing import Callable

from pydantic import ValidationError

from recruiter.domain.errors import ValidationRetryExhausted
from recruiter.ports.llm import LLMUsage, ModelT

logger = logging.getLogger(__name__)

#: messages -> (raw response text, (prompt_tokens, completion_tokens))
CallFn = Callable[[list[dict[str, str]]], tuple[str, tuple[int, int]]]


def complete_with_repair(
    *,
    call: CallFn,
    system_prompt: str,
    user_prompt: str,
    response_model: type[ModelT],
    provider_name: str,
    model_name: str,
    max_attempts: int,
) -> tuple[ModelT, LLMUsage]:
    """Call `call` until it yields JSON that validates against `response_model`.

    On a schema violation the validation errors are handed back to the model and
    it is asked to correct itself. One extra call recovers most structured-output
    failures; the alternative is losing a whole resume to a missing bracket.

    Raises:
        ValidationRetryExhausted: never validated within `max_attempts`.
    """
    started = time.monotonic()
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    usage = LLMUsage(provider=provider_name, model=model_name)
    last_raw: str | None = None

    for attempt in range(1, max_attempts + 1):
        usage.attempts = attempt
        raw, call_usage = call(messages)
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
            if attempt == max_attempts:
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
        f"{response_model.__name__} never validated after {max_attempts} attempts.",
        last_raw_response=last_raw,
    )
