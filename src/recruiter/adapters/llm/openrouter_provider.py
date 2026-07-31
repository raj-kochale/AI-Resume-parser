"""OpenRouter implementation of `LLMProvider`.

Third provider, added because the JD accuracy evaluation could not complete on
either of the first two: Groq's daily token budget was exhausted and the Google
key carries embedding quota but no `generate_content` quota. Being unable to
measure because one vendor said no is precisely the dependency the architecture
review called out.

Uses OpenRouter's OpenAI-compatible endpoint over plain HTTP rather than pulling
another SDK - the surface used here is one POST, and httpx is already present
transitively.
"""

import logging
from typing import Any

import httpx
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

API_URL = "https://openrouter.ai/api/v1/chat/completions"


class OpenRouterProvider(LLMProvider):
    """Structured JSON completion backed by OpenRouter."""

    name = "openrouter"

    def __init__(
        self,
        settings: Settings | None = None,
        client: Any | None = None,
        bucket: TokenBucket | None = None,
        model: str | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._model = model or self._settings.openrouter_model
        self._client = client or httpx.Client(
            timeout=self._settings.llm_timeout_seconds
        )
        self._bucket = bucket or TokenBucket(self._settings.llm_requests_per_second)

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[ModelT],
    ) -> tuple[ModelT, LLMUsage]:
        return complete_with_repair(
            call=self._call,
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
        wait=wait_exponential_jitter(initial=2, max=30),
        reraise=True,
    )
    def _call(self, messages: list[dict[str, str]]) -> tuple[str, tuple[int, int]]:
        self._bucket.acquire()
        try:
            response = self._client.post(
                API_URL,
                headers={
                    "Authorization": f"Bearer {self._settings.openrouter_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self._model,
                    "messages": messages,
                    "temperature": self._settings.llm_temperature,
                    "max_tokens": self._settings.llm_max_output_tokens,
                    "response_format": {"type": "json_object"},
                },
            )
        except httpx.HTTPError as exc:
            raise LLMError(f"OpenRouter transport error: {exc}") from exc

        if response.status_code != 200:
            raise LLMError(
                f"OpenRouter returned {response.status_code}: {response.text[:300]}"
            )

        payload = response.json()
        if "error" in payload:
            raise LLMError(f"OpenRouter error: {payload['error']}")

        try:
            content = payload["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as exc:
            raise LLMError(f"Unexpected OpenRouter response shape: {exc}") from exc

        usage = payload.get("usage") or {}
        return content, (
            usage.get("prompt_tokens", 0) or 0,
            usage.get("completion_tokens", 0) or 0,
        )
