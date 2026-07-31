"""Pure vector maths for semantic skill matching.

No IO, no network, no provider knowledge - this module only sees lists of
floats, so it stays in the domain layer and is fully unit-testable offline.

WHY Z-SCORES RATHER THAN A RAW COSINE THRESHOLD
-----------------------------------------------
Measured on `gemini-embedding-001` with real skill strings, raw cosine barely
separates a true match from noise:

    task_type=SEMANTIC_SIMILARITY   lowest true match 0.851 | highest non-match 0.843
    task_type=RETRIEVAL_QUERY       lowest true match 0.701 | highest non-match 0.664

A gap of 0.008-0.036 is not a threshold anyone should bet a hiring decision on -
short skill strings all cluster into a narrow, high band, so "similar" and
"unrelated" look nearly identical in absolute terms.

The ordering, however, is reliable. So instead of asking "is this cosine above
0.7?", we ask "is this far more similar than this requirement is to things it
has nothing to do with?" - scoring each similarity against a null distribution
built from fixed, deliberately unrelated skills.

WHY THE TWO SIDES ARE EMBEDDED DIFFERENTLY
------------------------------------------
Z-scores alone were not enough. With both sides embedded as RETRIEVAL_QUERY,
the genuine pair ("React" vs "component-based frontend UI development") scored
*below* an unrelated pair - a negative margin, i.e. no threshold exists:

    query=RETRIEVAL_QUERY  doc=RETRIEVAL_QUERY     lowest true 1.90 | highest false 2.57  (-0.67)
    query=RETRIEVAL_QUERY  doc=RETRIEVAL_DOCUMENT  lowest true 8.36 | highest false 6.58  (+1.78)

Requirements are queries, candidate skills are documents. Used as the
asymmetric pair they were designed to be, the signal works.

The surviving margin is real but modest (+1.78), which is why the threshold sits
deliberately close to the false-positive side. Re-run
`scripts/calibrate_semantic.py` after any change to the model, task types,
dimensionality or framing - the threshold is a property of all four, not a
universal constant.
"""

import math

from recruiter.ports.embeddings import Vector

__all__ = [
    "NULL_BASELINE_SKILLS",
    "SEMANTIC_Z_THRESHOLD",
    "cosine",
    "null_statistics",
    "z_score",
]

#: Fixed, deliberately unrelated "skills" used to build a null distribution for
#: each requirement. They are embedded once and cached forever, so the cost is a
#: one-off. Chosen to be plausible real skills from unrelated fields - random
#: noise strings would sit in a different part of the embedding space and make
#: the baseline too easy to beat.
NULL_BASELINE_SKILLS: tuple[str, ...] = (
    "baking sourdough bread",
    "equestrian dressage",
    "marine biology fieldwork",
    "floral arrangement",
    "tax auditing",
    "veterinary surgery",
)

#: Standard deviations above the null mean required to call it a match.
#: Calibrated with asymmetric query/document embedding: lowest true match 8.36,
#: highest false positive 6.58. 7.5 sits between them, deliberately nearer the
#: false-positive side - wrongly crediting a candidate with a skill is worse
#: than missing a synonym, because the string matcher already caught every
#: obvious case before this code runs.
SEMANTIC_Z_THRESHOLD = 7.5


def cosine(a: Vector, b: Vector) -> float:
    """Cosine similarity of two equal-length vectors, in [-1, 1].

    Returns 0.0 if either vector has zero magnitude, which is the neutral
    answer - an undefined angle should not read as a perfect match.
    """
    if len(a) != len(b):
        raise ValueError(f"vector length mismatch: {len(a)} != {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def null_statistics(
    target: Vector, baseline: list[Vector]
) -> tuple[float, float]:
    """Return `(mean, stdev)` of `target`'s similarity to the baseline vectors.

    This is the "what does unrelated look like, for this particular phrase?"
    reference point. It is computed per requirement because the compression of
    the similarity band varies from phrase to phrase.
    """
    if not baseline:
        raise ValueError("baseline must not be empty")
    sims = [cosine(target, vector) for vector in baseline]
    mean = sum(sims) / len(sims)
    variance = sum((s - mean) ** 2 for s in sims) / len(sims)
    return mean, math.sqrt(variance)


def z_score(value: float, mean: float, stdev: float) -> float:
    """How many standard deviations `value` sits above `mean`.

    A zero standard deviation means the baseline gave no spread to measure
    against; returning 0.0 makes that case fail closed (no rescue) rather than
    dividing by zero or reading as an infinitely good match.
    """
    if stdev == 0.0:
        return 0.0
    return (value - mean) / stdev
