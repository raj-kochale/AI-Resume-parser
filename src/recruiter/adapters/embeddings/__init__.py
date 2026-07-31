"""Embedding provider adapters."""

from recruiter.adapters.embeddings.cache import CachingEmbeddingProvider
from recruiter.adapters.embeddings.gemini import GeminiEmbeddingProvider

__all__ = ["CachingEmbeddingProvider", "GeminiEmbeddingProvider"]
