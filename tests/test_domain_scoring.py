"""Deterministic scoring tests.

The whole point of this module is that it is reproducible and explainable, so
it gets the densest coverage in the suite.
"""

import pytest

from recruiter.domain.models import JobDescription, Resume
from recruiter.domain.scoring import (
    normalize_skill,
    rule_score,
    skill_overlap,
)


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
    )
    assert rule_score(job, strong).score == 100.0


def test_rule_score_no_match(job):
    weak = Resume(skills=["Excel"], total_experience_years=0.0)
    result = rule_score(job, weak)
    assert result.score == 0.0
    assert len(result.required_missing) == 2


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
