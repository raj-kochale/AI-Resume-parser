"""Deterministic scoring tests.

The whole point of this module is that it is reproducible and explainable, so
it gets the densest coverage in the suite.
"""

import pytest

from recruiter.domain.models import JobDescription, Resume
from recruiter.domain.scoring import (
    WEIGHT_EDUCATION,
    WEIGHT_EXPERIENCE,
    WEIGHT_PREFERRED,
    WEIGHT_REQUIRED,
    normalize_skill,
    rule_score,
    skill_overlap,
)


def test_weights_sum_to_one():
    """A drift here silently rescales every score in the system."""
    total = WEIGHT_REQUIRED + WEIGHT_PREFERRED + WEIGHT_EXPERIENCE + WEIGHT_EDUCATION
    assert total == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ReactJS", "react"),
        ("React.js", "react"),
        ("  Python  ", "python"),
        ("TypeScript", "ts"),
        ("Node.js", "node"),
        ("C++", "c++"),
        ("C#", "c#"),
        ("Data Structures", "data structure"),
    ],
)
def test_normalize_skill(raw, expected):
    assert normalize_skill(raw) == expected


@pytest.mark.parametrize("token", ["AWS", "CSS", "Redis", "Class"])
def test_singularize_does_not_mangle_short_or_ss_words(token):
    """Guard against 'aws' -> 'aw'."""
    assert normalize_skill(token) == token.lower()


def test_skill_overlap_exact_and_substring():
    matched, missing = skill_overlap(["Python", "React"], ["python 3", "Django"])
    assert matched == ["Python"]
    assert missing == ["React"]


def test_skill_overlap_any_of_a_phrase():
    """A JD listing alternatives is satisfied by holding one of them."""
    requirement = (
        "Experience with at least one general-purpose programming language "
        "such as Java, Python, C++, Go"
    )
    matched, missing = skill_overlap([requirement], ["Python"])
    assert matched == [requirement]
    assert missing == []


def test_skill_overlap_reverse_containment_handles_plurals():
    matched, _ = skill_overlap(["Data structure implementation"], ["Data Structures"])
    assert matched == ["Data structure implementation"]


def test_skill_overlap_no_false_positives_for_unrelated_skills():
    """The lenient phrase matching must not match everything."""
    requirement = "Experience with Java, Python, C++, Go"
    matched, missing = skill_overlap([requirement], ["Excel", "PowerPoint"])
    assert matched == []
    assert missing == [requirement]


def test_rule_score_is_deterministic(job, resume):
    scores = {rule_score(job, resume).score for _ in range(50)}
    assert len(scores) == 1


def test_rule_score_perfect_match(job):
    strong = Resume(
        skills=["Python", "Data Structures", "AWS", "SQL"],
        total_experience_years=10.0,
        education=["B.Tech in Computer Science"],
    )
    assert rule_score(job, strong).score == 100.0


def test_rule_score_no_match(job):
    """Education is neutral-when-unknown, so the floor is not zero.

    The `job` fixture requires a degree and this resume states none, which
    scores 0.5 on that component rather than 0 - an unparseable education
    section is a gap to flag, not proof of absence.
    """
    weak = Resume(skills=["Excel"], total_experience_years=0.0)
    result = rule_score(job, weak)
    assert result.score == pytest.approx(100 * 0.15 * 0.5)  # education only
    assert len(result.required_missing) == 2
    assert result.education_met is None


def test_rule_score_floor_is_zero_when_education_also_fails():
    """With every component at zero the score really is zero."""
    job = JobDescription(
        role="SDE",
        required_skills=["Python"],
        preferred_skills=["AWS"],
        minimum_experience=5.0,
        education_requirements=["PhD in Computer Science"],
        responsibilities=["x"],
    )
    weak = Resume(
        skills=["Excel"], total_experience_years=0.0, education=["High School"]
    )
    assert rule_score(job, weak).score == 0.0


# --- education component -------------------------------------------------


def test_education_counts_toward_the_score(job):
    """Regression: education_requirements was extracted and never scored."""
    without = Resume(skills=["Python"], total_experience_years=3.0)
    with_degree = Resume(
        skills=["Python"],
        total_experience_years=3.0,
        education=["B.Tech in Computer Science"],
    )
    assert rule_score(job, with_degree).score > rule_score(job, without).score


def test_higher_degree_satisfies_a_lower_requirement(job):
    """A Master's meets a Bachelor's requirement; string matching says no."""
    result = rule_score(
        job,
        Resume(
            skills=["Python"],
            total_experience_years=3.0,
            education=["M.Tech in Computer Science"],
        ),
    )
    assert result.education_met is True


def test_components_are_reported_for_explainability(job, resume):
    result = rule_score(job, resume)
    assert set(result.components) == {
        "required_skills",
        "preferred_skills",
        "experience",
        "education",
    }
    assert all(0.0 <= v <= 1.0 for v in result.components.values())


def test_vague_job_scores_neutral_not_zero():
    """A JD with no stated requirements must not zero every candidate."""
    vague = JobDescription(
        role="Engineer",
        required_skills=[],
        preferred_skills=[],
        minimum_experience=None,
        education_requirements=[],
        responsibilities=[],
    )
    assert rule_score(vague, Resume()).score == 100.0


def test_unknown_experience_is_neutral_not_zero(job):
    """None years must not be treated as zero years."""
    unknown = Resume(skills=["Python", "Data Structures"], total_experience_years=None)
    known_zero = Resume(skills=["Python", "Data Structures"], total_experience_years=0.0)
    assert rule_score(job, unknown).score > rule_score(job, known_zero).score
    assert rule_score(job, unknown).experience_met is None


def test_experience_gap_reported(job):
    result = rule_score(job, Resume(skills=[], total_experience_years=5.0))
    assert result.experience_met is True
    assert result.experience_gap_years == 3.0

    short = rule_score(job, Resume(skills=[], total_experience_years=1.0))
    assert short.experience_met is False
    assert short.experience_gap_years == -1.0


def test_scores_discriminate_between_candidates(job):
    """Regression: every candidate once scored an identical 15.0."""
    candidates = [
        Resume(skills=["Python", "Data Structures", "AWS", "SQL"], total_experience_years=5.0),
        Resume(skills=["Python", "AWS"], total_experience_years=3.0),
        Resume(skills=["Python"], total_experience_years=1.0),
        Resume(skills=["Excel"], total_experience_years=0.0),
    ]
    scores = [rule_score(job, c).score for c in candidates]
    assert len(set(scores)) == len(scores), f"scores not discriminating: {scores}"
    assert scores == sorted(scores, reverse=True)
