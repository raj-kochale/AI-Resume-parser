"""Deterministic, LLM-free scoring.

Exists because of an explicit engineering rule: prefer deterministic code over
AI where possible. Skill overlap and experience gap are set arithmetic. Paying a
model to do set arithmetic is slow, expensive, non-reproducible, and - in a
hiring context - unexplainable to a regulator.

Everything here is pure: no IO, no network, no clock. Fully unit-testable.
"""

import re
import unicodedata

from recruiter.domain.education import match_education
from recruiter.domain.models import JobDescription, Resume

__all__ = [
    "RuleScore",
    "normalize_skill",
    "rule_score",
    "skill_overlap",
]

#: Common surface variants that should not count as a missing skill.
#: Intentionally small and hand-curated. The semantic version of this is the
#: embedding-similarity stage, which is not wired yet; until then an explicit
#: table is honest about what it does and does not know.
_ALIASES: dict[str, str] = {
    "reactjs": "react",
    "react.js": "react",
    "nodejs": "node",
    "node.js": "node",
    "javascript": "js",
    "typescript": "ts",
    "postgresql": "postgres",
    "golang": "go",
    "c sharp": "c#",
    "csharp": "c#",
    "objectoriented design principles": "oop",
    "object oriented design": "oop",
    "object-oriented design": "oop",
}

_PUNCT = re.compile(r"[^\w#+.\s]")
_SPACE = re.compile(r"\s+")


def _singularize(word: str) -> str:
    """Strip a trailing plural 's'. Deliberately naive.

    Guards short words and -ss/-us/-is endings so `aws`, `css`, `redis` and
    `class` survive. A real stemmer is not worth the dependency for this.
    """
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def normalize_skill(raw: str) -> str:
    """Fold a skill string to a comparable form.

    Lowercase, strip accents and punctuation (keeping `#`, `+`, `.` so that
    `C#`, `C++` and `.NET` survive), collapse whitespace, singularize each word,
    then apply aliases.
    """
    text = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode()
    text = _PUNCT.sub(" ", text.lower())
    text = _SPACE.sub(" ", text).strip()

    # Aliases are checked *before* singularizing. Order matters: "reactjs"
    # singularized first becomes "reactj", which matches no alias. Checked
    # after, "kubernetes" still folds via the singularize pass below.
    if text in _ALIASES:
        return _ALIASES[text]

    text = " ".join(_singularize(word) for word in text.split())
    return _ALIASES.get(text, text)


#: Boilerplate that wraps a real requirement. Stripped before tokenising.
_LEAD_INS = (
    "experience with",
    "experience from",
    "experience in",
    "knowledge of",
    "familiarity with",
    "proficiency in",
    "understanding of",
    "ability to",
    "demonstrated",
    "strong",
    "basic",
    "at least one",
    "one or more of the following",
    "such as",
    "including",
    "preferably",
    "e.g.",
    "etc",
)

#: A requirement phrase is a list of alternatives joined by these.
_SPLIT = re.compile(r",|;|/|\bor\b|\band\b|\(|\)")

#: Words too generic to be evidence of anything.
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "with", "in", "of", "to", "for", "on", "other", "than",
        "general", "purpose", "programming", "language", "languages", "systems",
        "system", "tools", "tool", "platforms", "platform", "development",
        "principles", "skills", "projects", "project", "based", "using", "work",
    }
)


def _phrase_tokens(phrase: str) -> list[str]:
    """Break a requirement phrase into the concrete things it actually names.

    "Experience with at least one general-purpose programming language such as
    Java, Python, C++, Go" -> ["java", "python", "c++", "go"]

    This exists because the JD extractor returns sentence-level requirements,
    not atomic skills, and a resume listing "Python" must still satisfy them.
    """
    text = phrase.lower()
    for lead in _LEAD_INS:
        text = text.replace(lead, " ")
    tokens: list[str] = []
    for chunk in _SPLIT.split(text):
        token = normalize_skill(chunk)
        if not token or token in _STOPWORDS:
            continue
        # Drop pure filler chunks, keep anything naming a technology.
        words = [w for w in token.split() if w not in _STOPWORDS]
        if not words:
            continue
        tokens.append(" ".join(words))
    return tokens


def _is_match(norm: str, have: set[str], have_joined: str) -> bool:
    """Does requirement token `norm` appear in the candidate's skills?"""
    if norm in have:
        return True
    if len(norm) < 3:
        return False
    # Forward: JD wants "python", resume says "python 3".
    if norm in have_joined:
        return True
    # Reverse: JD wants "data structure implementation", resume says
    # "data structures". Require >=4 chars so noise words cannot match.
    return any(len(skill) >= 4 and skill in norm for skill in have)


def skill_overlap(
    required: list[str],
    candidate: list[str],
    semantic_matches: frozenset[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Split `required` into (matched, missing) against `candidate`.

    Four matching strategies, cheapest first:
      1. exact match on the normalised form;
      2. substring containment ("python" satisfies "python 3");
      3. any-of over the phrase's tokens, so a requirement naming several
         acceptable alternatives is satisfied by holding any one of them;
      4. `semantic_matches` - requirement strings an embedding model judged to
         be satisfied. Supplied by the caller, never computed here: this module
         is pure and must not make network calls.

    Strategy 3 is deliberately lenient. A JD line listing seven acceptable
    languages is satisfied by one of them, and scoring it as missing - which is
    what strict matching did - made every candidate look identically unqualified.

    Strategy 4 is purely additive. `semantic_matches=None` (the default) makes
    this function behave exactly as it did before semantic matching existed, and
    a non-empty set can only move a requirement from `missing` to `matched` -
    never the reverse. Semantic matching therefore cannot lower a score.

    Returns the original (un-normalised) strings so output stays readable.
    """
    have = {normalize_skill(skill) for skill in candidate if skill.strip()}
    have_joined = " | ".join(have)
    rescued = semantic_matches or frozenset()

    matched: list[str] = []
    missing: list[str] = []
    for skill in required:
        norm = normalize_skill(skill)
        if not norm:
            continue
        if (
            _is_match(norm, have, have_joined)
            or any(_is_match(token, have, have_joined) for token in _phrase_tokens(skill))
            or skill in rescued
        ):
            matched.append(skill)
        else:
            missing.append(skill)
    return matched, missing


class RuleScore:
    """Deterministic score plus the evidence that produced it."""

    __slots__ = (
        "score",
        "required_matched",
        "required_missing",
        "preferred_matched",
        "experience_met",
        "experience_gap_years",
        "education_met",
        "education_detail",
        "components",
    )

    def __init__(
        self,
        score: float,
        required_matched: list[str],
        required_missing: list[str],
        preferred_matched: list[str],
        experience_met: bool | None,
        experience_gap_years: float | None,
        education_met: bool | None = None,
        education_detail: str = "",
        components: dict[str, float] | None = None,
    ) -> None:
        self.score = score
        self.required_matched = required_matched
        self.required_missing = required_missing
        self.preferred_matched = preferred_matched
        self.experience_met = experience_met
        self.experience_gap_years = experience_gap_years
        self.education_met = education_met
        self.education_detail = education_detail
        #: Per-component ratios (0-1) behind `score`. This is what makes a score
        #: explainable without re-deriving it, and what the LLM is handed to
        #: narrate rather than recompute.
        self.components = components or {}

    def as_dict(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__slots__}

    def __repr__(self) -> str:
        return f"RuleScore(score={self.score:.1f}, missing={len(self.required_missing)})"


# Weights are explicit and tunable. They are policy, not magic numbers, and in
# the SaaS build they become a per-org setting. They must sum to 1.0 - asserted
# below, because a silent drift here rescales every score in the system.
WEIGHT_REQUIRED = 0.50
WEIGHT_PREFERRED = 0.15
WEIGHT_EXPERIENCE = 0.20
WEIGHT_EDUCATION = 0.15

assert (
    abs(WEIGHT_REQUIRED + WEIGHT_PREFERRED + WEIGHT_EXPERIENCE + WEIGHT_EDUCATION - 1.0)
    < 1e-9
), "scoring weights must sum to 1.0"


def rule_score(
    job: JobDescription,
    resume: Resume,
    *,
    semantic_matches: frozenset[str] | None = None,
) -> RuleScore:
    """Score a resume against a job using arithmetic only. Always reproducible.

    Args:
        job: the parsed job description.
        resume: the parsed candidate resume.
        semantic_matches: requirement strings an embedding model judged to be
            satisfied despite no string match (see
            `services.semantic_skills`). Keyword-only and defaulting to None so
            that every existing caller keeps its exact previous behaviour.
            Passing a set can only raise a score, never lower it.

    Reproducible in both modes: given the same inputs - including the same
    `semantic_matches` - this returns the same score every time.
    """
    req_matched, req_missing = skill_overlap(
        job.required_skills, resume.skills, semantic_matches
    )
    pref_matched, _ = skill_overlap(
        job.preferred_skills, resume.skills, semantic_matches
    )

    required_total = len(req_matched) + len(req_missing)
    # No stated requirements -> neutral, not zero. Scoring a candidate 0 because
    # the JD was vague is a bug that reads as a judgement.
    required_ratio = (len(req_matched) / required_total) if required_total else 1.0

    preferred_total = len(job.preferred_skills)
    preferred_ratio = (len(pref_matched) / preferred_total) if preferred_total else 1.0

    experience_met: bool | None = None
    experience_gap: float | None = None
    if job.minimum_experience is None:
        experience_ratio = 1.0
    elif resume.total_experience_years is None:
        # Unknown is not the same as zero. Neutral, and flagged for a human.
        experience_ratio = 0.5
    else:
        needed = job.minimum_experience
        actual = resume.total_experience_years
        experience_met = actual >= needed
        experience_gap = round(actual - needed, 2)
        experience_ratio = 1.0 if experience_met else max(0.0, actual / needed)

    # Education was extracted from the start and never scored until now.
    # Level-aware, so a Master's satisfies a Bachelor's requirement - which
    # plain string matching gets backwards.
    education = match_education(job.education_requirements, resume.education)

    components = {
        "required_skills": round(required_ratio, 4),
        "preferred_skills": round(preferred_ratio, 4),
        "experience": round(experience_ratio, 4),
        "education": round(education.ratio, 4),
    }

    score = 100.0 * (
        WEIGHT_REQUIRED * required_ratio
        + WEIGHT_PREFERRED * preferred_ratio
        + WEIGHT_EXPERIENCE * experience_ratio
        + WEIGHT_EDUCATION * education.ratio
    )

    return RuleScore(
        score=round(score, 2),
        required_matched=req_matched,
        required_missing=req_missing,
        preferred_matched=pref_matched,
        experience_met=experience_met,
        experience_gap_years=experience_gap,
        education_met=education.met,
        education_detail=education.detail,
        components=components,
    )
