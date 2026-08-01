"""Semantic candidate search.

A recruiter types free text - "Python developer with Docker", "Cloud engineer
with 5 years" - and gets the candidate pool back, ranked.

Ranking is hybrid, for the reason the rest of this codebase keeps landing on:
embeddings are excellent at "is this the same kind of thing" and useless at "is
this >= 5". So the semantic part is an embedding cosine and the numeric part
(years of experience) is deterministic arithmetic, multiplied together. A
strong semantic match with too little experience is down-ranked, not dropped -
a recruiter should still see a promising near-miss.

Retrieval optimisations, all real and benchmarked in scripts/eval_search.py:
  - candidates are embedded once, in a single batched call, at index build;
  - vectors are stored normalised, so each query score is a plain dot product
    (no per-query norm recomputation);
  - the embedder is wrapped in the process cache, so a repeated query or a
    rebuilt index costs nothing.
"""

import logging
import math

from recruiter.domain.models import Resume
from recruiter.domain.search import candidate_document, parse_query
from recruiter.ports.embeddings import EmbeddingProvider, Vector

try:  # optional acceleration; the index works identically without it
    import numpy as _np
except ImportError:  # pragma: no cover - numpy is present transitively
    _np = None

logger = logging.getLogger(__name__)

__all__ = ["CandidateSearchIndex", "SearchResult"]

#: Credit for a candidate whose experience is unknown when the query asked for a
#: number. Not 1.0 (we cannot confirm they qualify) and not a hard drop (an
#: unparsed number is a gap to flag, not a disqualification) - the same
#: neutral-when-unknown stance as the scorer.
_UNKNOWN_YEARS_FACTOR = 0.85

#: Floor for the experience factor, so a very junior candidate for a senior
#: query sinks but does not vanish.
_MIN_YEARS_FACTOR = 0.3


class SearchResult:
    """One ranked candidate for a query."""

    __slots__ = (
        "candidate_id",
        "resume",
        "score",
        "semantic_score",
        "experience_factor",
        "reasons",
    )

    def __init__(
        self,
        candidate_id: str,
        resume: Resume,
        score: float,
        semantic_score: float,
        experience_factor: float,
        reasons: list[str],
    ) -> None:
        self.candidate_id = candidate_id
        self.resume = resume
        #: Final blended score, 0-1: semantic_score * experience_factor.
        self.score = score
        self.semantic_score = semantic_score
        self.experience_factor = experience_factor
        self.reasons = reasons

    def __repr__(self) -> str:
        return f"SearchResult({self.candidate_id!r}, score={self.score:.3f})"


def _normalise(vector: Vector) -> Vector:
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        return vector
    return [x / norm for x in vector]


class CandidateSearchIndex:
    """An in-memory semantic index over a candidate pool.

    Kept behind this small surface (`build` / `search`) so the storage can move
    to pgvector or Qdrant later without touching callers - the architecture
    review's plan. In-memory is correct at this scale; the interface is what
    matters for the migration.
    """

    def __init__(self, embedder: EmbeddingProvider) -> None:
        self._embedder = embedder
        self._ids: list[str] = []
        self._resumes: dict[str, Resume] = {}
        self._vectors: dict[str, Vector] = {}
        #: (N, D) matrix of the normalised vectors, row i for self._ids[i].
        #: Present only when numpy is available - lets one query score the whole
        #: pool as a single matrix-vector product instead of an N-row Python
        #: loop. Ranking identical either way; this is speed, not behaviour.
        self._matrix = None

    def __len__(self) -> int:
        return len(self._ids)

    def build(self, candidates: dict[str, Resume]) -> None:
        """Embed and index every candidate in one batched call.

        Documents with no usable text (an empty resume) are skipped rather than
        embedded - a zero vector would pollute ranking.
        """
        self._ids = []
        self._resumes = {}
        self._vectors = {}

        docs: list[str] = []
        ids: list[str] = []
        for candidate_id, resume in candidates.items():
            document = candidate_document(resume)
            if not document.strip():
                logger.warning("search.skip_empty candidate=%s", candidate_id)
                continue
            ids.append(candidate_id)
            docs.append(document)
            self._resumes[candidate_id] = resume

        if not docs:
            return

        # One batched embedding call for the whole pool, as documents.
        vectors = self._embedder.embed(docs, kind="document")
        for candidate_id, vector in zip(ids, vectors):
            self._ids.append(candidate_id)
            self._vectors[candidate_id] = _normalise(vector)  # normalise once

        if _np is not None:
            self._matrix = _np.asarray(
                [self._vectors[cid] for cid in self._ids], dtype=_np.float32
            )

        logger.info("search.indexed candidates=%d", len(self._ids))

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        """Return up to `top_k` candidates, best first.

        Empty index or empty query yields an empty list rather than raising -
        a search UI should show "no results", not an error.
        """
        if not self._ids or not query.strip():
            return []

        intent = parse_query(query)
        query_vector = _normalise(
            self._embedder.embed([intent.semantic_text], kind="query")[0]
        )

        semantics = self._semantic_scores(query_vector)

        results: list[SearchResult] = []
        for candidate_id, semantic in zip(self._ids, semantics):
            semantic = max(0.0, semantic)  # negatives are "unrelated", not ranked
            resume = self._resumes[candidate_id]
            factor, reason = self._experience_factor(intent.min_years, resume)

            reasons = [reason] if reason else []
            reasons.append(f"semantic match {semantic:.2f}")

            results.append(
                SearchResult(
                    candidate_id=candidate_id,
                    resume=resume,
                    score=round(semantic * factor, 4),
                    semantic_score=round(semantic, 4),
                    experience_factor=factor,
                    reasons=reasons,
                )
            )

        # Sort by score, then candidate_id for a stable, reproducible order.
        results.sort(key=lambda r: (-r.score, r.candidate_id))
        return results[:top_k]

    def _semantic_scores(self, query_vector: Vector) -> list[float]:
        """Cosine of the query against every candidate, aligned with self._ids.

        Vectors are pre-normalised, so cosine is a dot product. With numpy that
        is one matrix-vector product for the whole pool; without it, a Python
        loop. Both return identical numbers - see the parity test.
        """
        if self._matrix is not None:
            return (self._matrix @ _np.asarray(query_vector, dtype=_np.float32)).tolist()
        return [
            sum(q * c for q, c in zip(query_vector, self._vectors[cid]))
            for cid in self._ids
        ]

    @staticmethod
    def _experience_factor(
        min_years: float | None, resume: Resume
    ) -> tuple[float, str]:
        """Deterministic multiplier for the years constraint, with a reason."""
        if min_years is None:
            return 1.0, ""

        years = resume.total_experience_years
        if years is None:
            return _UNKNOWN_YEARS_FACTOR, f"experience unknown (query wants {min_years:g}y)"
        if years >= min_years:
            return 1.0, f"meets {min_years:g}y experience (has {years:g})"

        # Linear down to a floor: closer to the requirement keeps more credit.
        factor = max(_MIN_YEARS_FACTOR, years / min_years)
        return factor, f"below {min_years:g}y experience (has {years:g})"
