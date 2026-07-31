"""Deterministic education matching.

`JobDescription.education_requirements` was extracted from day one and never
scored - the field existed, was populated, and contributed nothing. This closes
that gap without an LLM, because comparing qualification levels is an ordering
problem, not a judgement one.

The rule that matters: a requirement is satisfied by an *equal or higher*
qualification. A job asking for a Bachelor's is satisfied by a Master's. Naive
string matching gets this backwards - "Bachelor's degree" does not appear
anywhere in "M.Tech in Computer Science", so a more qualified candidate scores
as unqualified.
"""

import re

__all__ = [
    "DEGREE_LEVELS",
    "EducationMatch",
    "degree_level",
    "match_education",
]

#: Ordered qualification levels. Higher satisfies lower.
DOCTORATE = 5
MASTERS = 4
BACHELORS = 3
DIPLOMA = 2
SCHOOL = 1
UNKNOWN = 0

#: Surface forms -> level. Matched on word boundaries against normalised text,
#: longest first, so "b.tech" is not shadowed by "b" and "mba" beats "ba".
DEGREE_LEVELS: tuple[tuple[str, int], ...] = (
    ("doctorate", DOCTORATE),
    ("doctoral", DOCTORATE),
    ("phd", DOCTORATE),
    ("ph d", DOCTORATE),
    ("dphil", DOCTORATE),
    ("masters", MASTERS),
    ("master", MASTERS),
    ("mba", MASTERS),
    ("mtech", MASTERS),
    ("m tech", MASTERS),
    ("msc", MASTERS),
    ("m sc", MASTERS),
    ("ms", MASTERS),
    ("m s", MASTERS),  # "M.S." normalises to "m s"
    ("me", MASTERS),
    ("m e", MASTERS),  # "M.E." normalises to "m e"
    ("mca", MASTERS),
    ("postgraduate", MASTERS),
    ("bachelors", BACHELORS),
    ("bachelor", BACHELORS),
    ("btech", BACHELORS),
    ("b tech", BACHELORS),
    ("bsc", BACHELORS),
    ("b sc", BACHELORS),
    ("bs", BACHELORS),
    ("be", BACHELORS),
    ("b e", BACHELORS),  # "B.E." normalises to "b e"
    ("ba", BACHELORS),
    ("bca", BACHELORS),
    ("bcom", BACHELORS),
    ("b com", BACHELORS),
    ("undergraduate", BACHELORS),
    ("diploma", DIPLOMA),
    ("associate", DIPLOMA),
    ("high school", SCHOOL),
    ("secondary", SCHOOL),
)

_PUNCT = re.compile(r"[^\w\s]")
_SPACE = re.compile(r"\s+")


def _normalise(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace.

    Punctuation removal is what makes "B.Tech", "B Tech" and "BTech" the same
    token, which is how they actually appear across real resumes.
    """
    cleaned = _PUNCT.sub(" ", text.lower())
    return _SPACE.sub(" ", cleaned).strip()


def degree_level(text: str) -> int:
    """Highest qualification level named anywhere in `text`.

    Returns `UNKNOWN` (0) when nothing recognisable appears. A single string may
    name several ("Bachelor's or Master's") - the highest wins, because the
    requirement is satisfiable at that level.
    """
    normalised = f" {_normalise(text)} "
    best = UNKNOWN
    for surface, level in DEGREE_LEVELS:
        # Word-boundary match, so "ms" does not fire inside "systems".
        if f" {surface} " in normalised:
            best = max(best, level)
    return best


class EducationMatch:
    """Outcome of comparing a candidate's education to a job's requirements."""

    __slots__ = ("ratio", "met", "required_level", "candidate_level", "detail")

    def __init__(
        self,
        ratio: float,
        met: bool | None,
        required_level: int,
        candidate_level: int,
        detail: str,
    ) -> None:
        self.ratio = ratio
        self.met = met
        self.required_level = required_level
        self.candidate_level = candidate_level
        self.detail = detail

    def __repr__(self) -> str:
        return f"EducationMatch(ratio={self.ratio:.2f}, met={self.met})"


#: Credit for a candidate who is one level short. Not zero: a Bachelor's holder
#: applying to a Master's-preferred role is a weaker match, not a non-match.
_ONE_LEVEL_SHORT = 0.6
_TWO_LEVELS_SHORT = 0.3


def match_education(
    required: list[str], candidate_education: list[str]
) -> EducationMatch:
    """Score a candidate's education against a job's requirements.

    Neutral (1.0) when the job states no recognisable requirement - scoring a
    candidate down because the JD was vague is a bug that reads as a judgement.

    Unknown-but-required education scores 0.5 and reports `met=None`, so a
    resume whose education could not be parsed is flagged for a human rather
    than silently failed.
    """
    required_level = max((degree_level(item) for item in required), default=UNKNOWN)

    if required_level == UNKNOWN:
        return EducationMatch(
            ratio=1.0,
            met=None,
            required_level=UNKNOWN,
            candidate_level=UNKNOWN,
            detail="no recognisable education requirement stated",
        )

    candidate_level = max(
        (degree_level(item) for item in candidate_education), default=UNKNOWN
    )

    if candidate_level == UNKNOWN:
        return EducationMatch(
            ratio=0.5,
            met=None,
            required_level=required_level,
            candidate_level=UNKNOWN,
            detail="candidate education could not be determined - needs review",
        )

    if candidate_level >= required_level:
        return EducationMatch(
            ratio=1.0,
            met=True,
            required_level=required_level,
            candidate_level=candidate_level,
            detail=f"level {candidate_level} meets required {required_level}",
        )

    gap = required_level - candidate_level
    ratio = {1: _ONE_LEVEL_SHORT, 2: _TWO_LEVELS_SHORT}.get(gap, 0.0)
    return EducationMatch(
        ratio=ratio,
        met=False,
        required_level=required_level,
        candidate_level=candidate_level,
        detail=f"level {candidate_level} is {gap} short of required {required_level}",
    )
