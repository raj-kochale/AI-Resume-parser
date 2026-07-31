"""Gemini implementation of `EmbeddingProvider`.

Groq has no embeddings endpoint, so this uses Google's - the one other
credential this project already carries.

Two settings here are empirical, not defaults:

Asymmetric task types (`RETRIEVAL_QUERY` for requirements, `RETRIEVAL_DOCUMENT`
for candidate skills)
    These are designed as a pair and must be used as one. Measured z-score
    margins between the lowest true match and the highest false positive:

        query=RETRIEVAL_QUERY, doc=RETRIEVAL_QUERY      -0.67  (unusable)
        query=RETRIEVAL_QUERY, doc=RETRIEVAL_DOCUMENT   +1.78  (works)

    Symmetric embedding scored a genuine synonym pair *below* an unrelated
    pair. SEMANTIC_SIMILARITY was worse still. Absolute cosine remains a poor
    signal either way, which is why `domain.similarity` scores against a null
    baseline rather than a fixed threshold.

`output_dimensionality=768`
    The model defaults to 3072. 768 is a quarter of the payload and, because
    every comparison here is a cosine between two vectors from this same model,
    loses nothing that affects ranking. It is also the dimensionality the
    z-threshold in `domain.similarity` was calibrated at - changing it means
    re-running the calibration.
"""

import logging

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from recruiter.config import Settings, get_settings
from recruiter.domain.errors import EmbeddingError
from recruiter.ports.embeddings import EmbeddingKind, EmbeddingProvider, Vector

logger = logging.getLogger(__name__)

#: Batch ceiling per request. Gemini accepts more, but smaller batches fail
#: cheaper and retry faster.
MAX_BATCH = 100

#: Port-level kind -> Gemini task type.
_TASK_TYPES: dict[str, str] = {
    "query": "RETRIEVAL_QUERY",
    "document": "RETRIEVAL_DOCUMENT",
}


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Embeds text via Google's Gemini embedding model."""

    name = "gemini"

    def __init__(
        self,
        settings: Settings | None = None,
        client: object | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self.dimensions = self._settings.embedding_dimensions
        self._model = self._settings.embedding_model
        # Imported lazily and injected for tests, so neither importing this
        # module nor running the suite requires the SDK or a credential.
        self._client = client
        if self._client is None:
            self._client = self._build_client()

    def _build_client(self) -> object:
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise EmbeddingError(
                "google-genai is not installed; run `uv sync`."
            ) from exc
        return genai.Client(api_key=self._settings.google_key)

    def embed(
        self, texts: list[str], *, kind: EmbeddingKind = "document"
    ) -> list[Vector]:
        if not texts:
            return []
        task_type = _TASK_TYPES[kind]
        vectors: list[Vector] = []
        for start in range(0, len(texts), MAX_BATCH):
            vectors.extend(
                self._embed_batch(texts[start : start + MAX_BATCH], task_type)
            )
        logger.debug(
            "embeddings.ok count=%d dims=%d kind=%s", len(vectors), self.dimensions, kind
        )
        return vectors

    @retry(
        retry=retry_if_exception_type(EmbeddingError),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=1, max=20),
        reraise=True,
    )
    def _embed_batch(self, batch: list[str], task_type: str) -> list[Vector]:
        from google.genai import types

        try:
            response = self._client.models.embed_content(
                model=self._model,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.dimensions,
                ),
            )
        except Exception as exc:  # SDK raises a wide range of transport errors
            raise EmbeddingError(f"Gemini embedding call failed: {exc}") from exc

        embeddings = getattr(response, "embeddings", None) or []
        if len(embeddings) != len(batch):
            raise EmbeddingError(
                f"expected {len(batch)} embeddings, got {len(embeddings)}"
            )
        return [list(item.values) for item in embeddings]
