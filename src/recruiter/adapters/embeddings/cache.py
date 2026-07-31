"""Caching decorator for any `EmbeddingProvider`.

Skill strings repeat relentlessly - "Python" appears in most resumes, and the
null baseline and every job requirement are identical across an entire
screening. Embedding them once per process turns a per-resume cost into a
per-run one.

Implemented as a decorator rather than baked into the Gemini adapter so the
caching is testable on its own and applies to any future provider
(Open/Closed - adding a provider does not mean re-implementing the cache).
"""

import logging

from recruiter.ports.embeddings import EmbeddingKind, EmbeddingProvider, Vector

logger = logging.getLogger(__name__)


class CachingEmbeddingProvider(EmbeddingProvider):
    """Wraps a provider and memoises embeddings by exact text.

    The cache key is `(kind, text)`. Including the kind is not optional: the
    same string embedded as a query and as a document produces different
    vectors, and serving one for the other would silently corrupt every
    similarity score downstream.

    One instance wraps one provider, so vectors from different models - which
    are not comparable - can never end up in the same cache.
    """

    def __init__(self, inner: EmbeddingProvider) -> None:
        self._inner = inner
        self._cache: dict[tuple[str, str], Vector] = {}
        self.hits = 0
        self.misses = 0

    @property
    def name(self) -> str:
        return f"cached:{self._inner.name}"

    @property
    def dimensions(self) -> int:
        return self._inner.dimensions

    def embed(
        self, texts: list[str], *, kind: EmbeddingKind = "document"
    ) -> list[Vector]:
        # Only the texts we have never seen go to the provider. De-duplicated
        # first, because a single call frequently repeats the same skill.
        unseen = [t for t in dict.fromkeys(texts) if (kind, t) not in self._cache]

        if unseen:
            fresh = self._inner.embed(unseen, kind=kind)
            self._cache.update(((kind, t), v) for t, v in zip(unseen, fresh))

        self.hits += len(texts) - len(unseen)
        self.misses += len(unseen)
        return [self._cache[(kind, text)] for text in texts]

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "size": len(self._cache)}
