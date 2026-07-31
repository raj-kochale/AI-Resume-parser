"""Rescue required skills that string matching missed but the candidate has.

The problem this solves: a job asking for "React" and a resume saying "built
component-based frontend UIs" describe the same competence in words that share
no substring. `domain.scoring` reports it as missing, which both understates the
candidate and shows the recruiter a wrong "missing skills" list.

Design constraints this respects:

  - Runs only on requirements string matching already marked missing. The
    obvious cases are handled for free; embeddings are spent only on the
    residue.
  - Purely additive. Returns a set of rescued requirement strings that
    `rule_score` treats as matched, so it can only raise a score.
  - Degrades rather than fails. Any embedding error is logged and returns an
    empty set - a candidate is scored on string matching alone rather than
    dropped from the batch.
  - Scores against a null baseline rather than a fixed cosine threshold. See
    the module docstring in `domain.similarity` for the measurements that
    forced this.
"""

import logging

from recruiter.domain.errors import EmbeddingError
from recruiter.domain.similarity import (
    NULL_BASELINE_SKILLS,
    SEMANTIC_Z_THRESHOLD,
    cosine,
    null_statistics,
    z_score,
)
from recruiter.ports.embeddings import EmbeddingProvider, Vector

logger = logging.getLogger(__name__)

#: Bare skill strings embed poorly - "React" alone carries little context. A
#: short uniform frame puts every string in the same register, which is what the
#: threshold was calibrated against.
_FRAME = "skill: {}"


def rescue_missing_skills(
    missing: list[str],
    candidate_skills: list[str],
    embedder: EmbeddingProvider,
    *,
    threshold: float = SEMANTIC_Z_THRESHOLD,
) -> frozenset[str]:
    """Return the subset of `missing` the candidate plausibly does have.

    Args:
        missing: requirement strings `skill_overlap` could not match.
        candidate_skills: the candidate's skills, as extracted.
        embedder: any `EmbeddingProvider`.
        threshold: standard deviations above the null baseline required.

    Returns:
        Requirement strings to treat as matched. Empty on any failure.
    """
    if not missing or not candidate_skills:
        return frozenset()

    baseline = list(NULL_BASELINE_SKILLS)

    try:
        # Asymmetric on purpose. Requirements are what we are searching *for*
        # (queries); the candidate's skills and the null baseline are the corpus
        # being searched (documents). Embedding both sides the same way was
        # measured to break the signal entirely - see domain.similarity.
        missing_vecs: list[Vector] = embedder.embed(
            [_FRAME.format(text) for text in missing], kind="query"
        )
        skill_vecs: list[Vector] = embedder.embed(
            [_FRAME.format(text) for text in candidate_skills], kind="document"
        )
        baseline_vecs: list[Vector] = embedder.embed(
            [_FRAME.format(text) for text in baseline], kind="document"
        )
    except EmbeddingError as exc:
        # Optional enhancement: never let it take the candidate down with it.
        logger.warning("semantic.unavailable error=%s - using string matching", exc)
        return frozenset()

    rescued: list[str] = []
    for requirement, vector in zip(missing, missing_vecs):
        best = max(cosine(vector, skill) for skill in skill_vecs)
        mean, stdev = null_statistics(vector, baseline_vecs)
        score = z_score(best, mean, stdev)
        if score >= threshold:
            rescued.append(requirement)
            logger.info(
                "semantic.rescued z=%.1f requirement=%r", score, requirement[:60]
            )
        else:
            logger.debug(
                "semantic.rejected z=%.1f requirement=%r", score, requirement[:60]
            )

    return frozenset(rescued)
