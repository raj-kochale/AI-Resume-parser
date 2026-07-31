"""Port for turning text into vectors.

Kept deliberately narrow - one batch call in, vectors out. Nothing about
Gemini, Qdrant or HTTP leaks through, so the service layer can be tested with a
deterministic fake and the provider can be swapped without touching callers.
"""

from typing import Literal, Protocol, runtime_checkable

#: A single embedding. Plain floats rather than numpy so the domain layer stays
#: dependency-free; these vectors are short and the volumes here are small.
Vector = list[float]

#: Which side of an asymmetric comparison a text sits on.
#:
#: This is not decoration. Measured on gemini-embedding-001, embedding both
#: sides identically fails outright - a true synonym pair scored *below* an
#: unrelated pair (margin -0.67). Embedding the requirement as a query and the
#: candidate's skills as documents separates them cleanly (margin +1.78).
#: Providers without this distinction can ignore the argument.
EmbeddingKind = Literal["query", "document"]


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Embeds short texts (skill names, requirement phrases) into vectors."""

    name: str
    dimensions: int

    def embed(
        self, texts: list[str], *, kind: EmbeddingKind = "document"
    ) -> list[Vector]:
        """Return one vector per input, in the same order.

        Args:
            texts: short strings to embed.
            kind: `"query"` for the thing being looked for (a job requirement),
                `"document"` for the corpus being searched (a candidate's
                skills). Vectors of different kinds are still comparable to each
                other - that asymmetry is the point.

        Implementations should batch and cache: the same skill strings recur
        constantly across resumes, and re-embedding them is pure waste.

        Raises:
            EmbeddingError: the provider failed after retries.
        """
        ...
