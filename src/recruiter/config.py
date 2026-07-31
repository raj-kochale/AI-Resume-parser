"""Typed application configuration.

Replaces the original module-level `os.getenv` + bare `raise ValueError`.

Two things change and both are deliberate:

1. Settings are *validated*, not just fetched. A typo in `RECRUITER_LLM_TEMPERATURE`
   now fails at startup with a field-level message rather than at the first API
   call with a provider-side 400.
2. Settings are loaded through a cached accessor rather than at import time.
   Importing a module must never require credentials - that is what made the
   original file impossible to unit-test or import from a web process.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from recruiter.domain.errors import RecruiterError


class ConfigError(RecruiterError):
    """Raised when configuration is missing or invalid."""


class Settings(BaseSettings):
    """All runtime configuration, resolved from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="",
        extra="ignore",
        case_sensitive=False,
    )

    # --- credentials -------------------------------------------------------
    # SecretStr so an accidental log/repr of Settings prints '**********'
    # rather than the key itself.
    groq_api_key: SecretStr = Field(default=SecretStr(""), alias="GROQ_API_KEY")
    # Only needed when semantic matching is enabled; Groq has no embeddings API.
    google_api_key: SecretStr = Field(default=SecretStr(""), alias="GOOGLE_API_KEY")
    # Third provider. Exists so a single vendor's quota cannot halt work.
    openrouter_api_key: SecretStr = Field(
        default=SecretStr(""), alias="OPENROUTER_API_KEY"
    )

    # --- LLM behaviour -----------------------------------------------------
    # Pinned model id, not a floating alias: a silently-upgraded model changes
    # every score in the system with no code change and no audit trail.
    llm_model: str = Field(
        default="llama-3.3-70b-versatile", alias="RECRUITER_LLM_MODEL"
    )
    # 0 by default. Hiring decisions must be reproducible; the original left
    # this at the provider default, so the same resume could score differently
    # on a re-run.
    llm_temperature: float = Field(default=0.0, alias="RECRUITER_LLM_TEMPERATURE")
    # Fallback provider, used when Groq's quota is exhausted. Pinned for the
    # same reason as the Groq model id.
    gemini_llm_model: str = Field(
        default="gemini-2.0-flash", alias="RECRUITER_GEMINI_MODEL"
    )
    openrouter_model: str = Field(
        default="meta-llama/llama-3.3-70b-instruct",
        alias="RECRUITER_OPENROUTER_MODEL",
    )
    llm_max_retries: int = Field(default=3, alias="RECRUITER_LLM_MAX_RETRIES")
    llm_timeout_seconds: float = Field(default=60.0, alias="RECRUITER_LLM_TIMEOUT")
    # Cost/latency safety net, not a normal-path lever: observed completions on
    # this workload top out around 400 tokens (see README token notes). 800
    # leaves headroom for a verbose model on a large resume while capping the
    # worst case - an unbounded completion on a stuck/rambling response - which
    # the original code had no guard against at all.
    llm_max_output_tokens: int = Field(
        default=800, alias="RECRUITER_LLM_MAX_OUTPUT_TOKENS"
    )

    # Requests/second ceiling shared by the pipeline. Replaces the hardcoded
    # `time.sleep(5)` that sat between every call.
    llm_requests_per_second: float = Field(
        default=0.5, alias="RECRUITER_LLM_RPS"
    )

    # --- semantic skill matching (optional) --------------------------------
    # Off by default. String matching is free and deterministic; enabling this
    # adds an embedding call per screening in exchange for catching synonyms
    # that string matching cannot ("React" vs "component-based frontend work").
    semantic_matching: bool = Field(
        default=False, alias="RECRUITER_SEMANTIC_MATCHING"
    )
    embedding_model: str = Field(
        default="gemini-embedding-001", alias="RECRUITER_EMBEDDING_MODEL"
    )
    # Calibrated, not a default. Changing it invalidates the z-threshold in
    # domain.similarity - re-run scripts/calibrate_semantic.py if you touch it.
    # Task types are not configurable: they are an asymmetric pair fixed in the
    # Gemini adapter, and getting them wrong silently destroys the signal.
    embedding_dimensions: int = Field(
        default=768, alias="RECRUITER_EMBEDDING_DIMENSIONS"
    )

    # --- OCR fallback for scanned PDFs (optional) --------------------------
    # Off by default. Only ever runs on a PDF whose text layer already proved
    # unusable, so enabling it costs nothing for normal PDFs - but the first
    # scanned file pays a one-off model load of a few seconds.
    ocr_enabled: bool = Field(default=False, alias="RECRUITER_OCR_ENABLED")
    ocr_scale: float = Field(default=2.0, alias="RECRUITER_OCR_SCALE")

    # --- io ----------------------------------------------------------------
    resume_dir: Path = Field(default=Path("resumes"), alias="RECRUITER_RESUME_DIR")
    log_level: str = Field(default="INFO", alias="RECRUITER_LOG_LEVEL")

    @field_validator("llm_temperature")
    @classmethod
    def _check_temperature(cls, value: float) -> float:
        if not 0.0 <= value <= 2.0:
            raise ValueError("llm_temperature must be between 0.0 and 2.0")
        return value

    @field_validator("llm_requests_per_second")
    @classmethod
    def _check_rps(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("llm_requests_per_second must be > 0")
        return value

    @property
    def groq_key(self) -> str:
        """The Groq key, or raise a clear, actionable error if unset.

        Preserves the original fail-fast behaviour; only the message changed
        (the original was `ValueError("API key kaha hai bhai")`).
        """
        key = self.groq_api_key.get_secret_value()
        if not key:
            raise ConfigError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and fill it in."
            )
        return key

    @property
    def google_key(self) -> str:
        """The Google key, or raise with the flag that requires it named."""
        key = self.google_api_key.get_secret_value()
        if not key:
            raise ConfigError(
                "GOOGLE_API_KEY is not set, which semantic matching requires "
                "(Groq has no embeddings API). Either set it in .env or run "
                "without --semantic."
            )
        return key

    @property
    def openrouter_key(self) -> str:
        """The OpenRouter key, or raise naming what needs it."""
        key = self.openrouter_api_key.get_secret_value()
        if not key:
            raise ConfigError("OPENROUTER_API_KEY is not set.")
        return key

    @property
    def has_google_key(self) -> bool:
        """Whether semantic matching can run. Used to degrade, not to fail."""
        return bool(self.google_api_key.get_secret_value())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton.

    Cached so .env is parsed once. Call `get_settings.cache_clear()` in tests
    that need to vary the environment.
    """
    return Settings()
