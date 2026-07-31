"""Gemini implementation of `LLMProvider`.

Added as a second provider so a single vendor's daily quota cannot halt work -
the exact failure that stalled the JD accuracy evaluation mid-corpus. This is
what the `LLMProvider` port was for: the services, prompts and repair loop are
untouched, and only this adapter is new.

Differences from Groq, all handled here so nothing above notices:
  - Gemini has no `system` role. The system prompt is passed via
    `system_instruction` instead of being folded into the conversation.
  - JSON mode is `response_mime_type`, and unlike Groq it does not require the
    word "json" to appear in the prompt.
"""

import logging
from typing import Any

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from recruiter.adapters.llm.rate_limit import TokenBucket
from recruiter.adapters.llm.structured import complete_with_repair
from recruiter.config import Settings, get_settings
from recruiter.domain.errors import LLMError
from recruiter.ports.llm import LLMProvider, LLMUsage, ModelT

logger = logging.getLogger(__name__)


class GeminiProvider(LLMProvider):
    """Structured JSON completion backed by Google Gemini."""

    name = "gemini"

    def __init__(
        self,
        settings: Settings | None = None,
        client: Any | None = None,
        bucket: TokenBucket | None = None,
        model: str | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._model = model or self._settings.gemini_llm_model
        self._client = client if client is not None else self._build_client()
        self._bucket = bucket or TokenBucket(self._settings.llm_requests_per_second)

    def _build_client(self) -> Any:
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - dependency declared
            raise LLMError("google-genai is not installed; run `uv sync`.") from exc
        return genai.Client(api_key=self._settings.google_key)

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[ModelT],
    ) -> tuple[ModelT, LLMUsage]:
        return complete_with_repair(
            call=lambda messages: self._call(system_prompt, messages),
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            provider_name=self.name,
            model_name=self._model,
            max_attempts=self._settings.llm_max_retries,
        )

    @retry(
        retry=retry_if_exception_type(LLMError),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=1, max=30),
        reraise=True,
    )
    def _call(
        self, system_prompt: str, messages: list[dict[str, str]]
    ) -> tuple[str, tuple[int, int]]:
        from google.genai import types

        self._bucket.acquire()

        # The repair loop speaks in system/user/assistant messages; Gemini wants
        # the system prompt out-of-band and "model" rather than "assistant".
        contents = [
            types.Content(
                role="model" if m["role"] == "assistant" else "user",
                parts=[types.Part(text=m["content"])],
            )
            for m in messages
            if m["role"] != "system"
        ]

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    temperature=self._settings.llm_temperature,
                    max_output_tokens=self._settings.llm_max_output_tokens,
                ),
            )
        except Exception as exc:
            raise LLMError(f"Gemini call failed: {exc}") from exc

        meta = getattr(response, "usage_metadata", None)
        tokens = (
            getattr(meta, "prompt_token_count", 0) or 0,
            getattr(meta, "candidates_token_count", 0) or 0,
        )
        return (response.text or ""), tokens
