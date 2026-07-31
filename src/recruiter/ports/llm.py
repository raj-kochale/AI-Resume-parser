"""Port for structured LLM completion.

Services depend on this Protocol, never on `groq.Groq` directly. That is what
makes provider failover (and offline unit tests) a constructor argument rather
than a rewrite.

Deliberately narrow: the only operation the domain needs is "given a system and
user prompt, give me back an instance of this Pydantic model". Streaming, chat
history and tool calling are not modelled because nothing needs them yet.
"""

from typing import Protocol, TypeVar

from pydantic import BaseModel

ModelT = TypeVar("ModelT", bound=BaseModel)


class LLMUsage(BaseModel):
    """Token accounting for a single call. Fed to metering and cost alerts."""

    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    latency_ms: float = 0.0
    attempts: int = 1

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMProvider(Protocol):
    """Returns validated, schema-conformant objects from a language model."""

    name: str

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[ModelT],
    ) -> tuple[ModelT, LLMUsage]:
        """Call the model and validate its JSON against `response_model`.

        Returns the parsed model plus usage. Implementations are expected to
        retry transient failures and to attempt schema repair before giving up.

        Raises:
            LLMError: transport failed after retries.
            ValidationRetryExhausted: model never produced conformant JSON.
        """
        ...
