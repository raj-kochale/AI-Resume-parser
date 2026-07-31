"""Ports: the interfaces the domain and services depend on.

Adapters implement these. Depending on a Protocol rather than a concrete class
is what keeps the service layer testable without network or filesystem access
(Dependency Inversion).
"""

from recruiter.ports.embeddings import EmbeddingProvider, Vector
from recruiter.ports.reader import DocumentReader

__all__ = ["DocumentReader", "EmbeddingProvider", "Vector"]
