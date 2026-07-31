"""Scores one extracted `JobDescription` against its expectation.

Pure: takes a parsed object and an expectation, returns a result. No IO, no
model call - so the scoring logic itself is unit-testable offline, which matters
because a broken scorer would silently report false accuracy.
"""

from dataclasses import dataclass, field

from recruiter.domain.models import JobDescription
from recruiter.domain.scoring import normalize_skill
from recruiter.evals.jd_cases import JDExpectation

#: Field weights. Experience and the required/preferred split are weighted
#: highest because they are the fields that feed the deterministic scorer -
#: getting them wrong changes candidate scores, whereas a thin responsibilities
#: list is merely cosmetic.
WEIGHTS: dict[str, float] = {
    "role": 1.0,
    "experience": 2.0,
    "required_skills": 2.0,
    "bucket_split": 2.0,
    "preferred_skills": 1.0,
    "education": 1.0,
    "responsibilities": 1.0,
}


@dataclass(slots=True)
class FieldResult:
    name: str
    passed: bool
    detail: str = ""

    @property
    def weight(self) -> float:
        return WEIGHTS[self.name]


@dataclass(slots=True)
class JDEvalResult:
    filename: str
    fields: list[FieldResult] = field(default_factory=list)

    @property
    def score(self) -> float:
        """Weighted percentage of checks passed."""
        total = sum(f.weight for f in self.fields)
        if not total:
            return 0.0
        earned = sum(f.weight for f in self.fields if f.passed)
        return round(100.0 * earned / total, 1)

    @property
    def failures(self) -> list[FieldResult]:
        return [f for f in self.fields if not f.passed]


def _contains_any(haystack: str, needles: list[str]) -> bool:
    low = haystack.lower()
    return any(needle.lower() in low for needle in needles)


def _skill_present(target: str, skills: list[str]) -> bool:
    """Is `target` represented anywhere in `skills`?

    Uses the same normalisation the scorer uses, so the eval measures what the
    pipeline will actually see rather than raw strings.
    """
    target_norm = normalize_skill(target)
    blob = " | ".join(normalize_skill(s) for s in skills)
    return target_norm in blob


def evaluate_case(
    parsed: JobDescription, expected: JDExpectation
) -> JDEvalResult:
    """Score one extraction. Every check is independent and reported."""
    result = JDEvalResult(filename=expected.filename)

    # --- role -----------------------------------------------------------
    result.fields.append(
        FieldResult(
            "role",
            _contains_any(parsed.role, expected.role_contains),
            f"got {parsed.role!r}, wanted one of {expected.role_contains}",
        )
    )

    # --- experience -----------------------------------------------------
    if expected.experience_absent:
        ok = parsed.minimum_experience is None
        detail = f"got {parsed.minimum_experience}, wanted null (JD states none)"
    else:
        ok = parsed.minimum_experience == expected.min_experience
        detail = f"got {parsed.minimum_experience}, wanted {expected.min_experience}"
    result.fields.append(FieldResult("experience", ok, detail))

    # --- required skills present ----------------------------------------
    missing = [
        s
        for s in expected.required_skills_include
        if not _skill_present(s, parsed.required_skills)
    ]
    result.fields.append(
        FieldResult("required_skills", not missing, f"missing {missing}")
    )

    # --- bucket split ----------------------------------------------------
    # The failure that actually distorts scoring: a "nice to have" landing in
    # required makes every candidate look under-qualified.
    leaked = [
        s
        for s in expected.required_skills_exclude
        if _skill_present(s, parsed.required_skills)
    ]
    result.fields.append(
        FieldResult(
            "bucket_split",
            not leaked,
            f"preferred-only skills leaked into required: {leaked}",
        )
    )

    # --- preferred skills present ---------------------------------------
    pref_missing = [
        s
        for s in expected.preferred_skills_include
        if not _skill_present(s, parsed.preferred_skills)
    ]
    result.fields.append(
        FieldResult("preferred_skills", not pref_missing, f"missing {pref_missing}")
    )

    # --- education -------------------------------------------------------
    education_blob = " | ".join(parsed.education_requirements)
    result.fields.append(
        FieldResult(
            "education",
            _contains_any(education_blob, expected.education_includes),
            f"got {parsed.education_requirements}, "
            f"wanted one of {expected.education_includes}",
        )
    )

    # --- responsibilities -------------------------------------------------
    count = len(parsed.responsibilities)
    result.fields.append(
        FieldResult(
            "responsibilities",
            count >= expected.min_responsibilities,
            f"got {count}, wanted >= {expected.min_responsibilities}",
        )
    )

    return result
