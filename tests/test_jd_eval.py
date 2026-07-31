"""Tests for the JD evaluation harness.

The scorer is tested before it is trusted: a scorer with an inverted check would
report high accuracy on a broken parser, which is worse than having no eval.
"""

from pathlib import Path

import pytest

from recruiter.domain.models import JobDescription
from recruiter.evals import JD_CASES, evaluate_case
from recruiter.evals.jd_cases import JDExpectation

JD_DIR = Path("data/jds")


def _jd(**overrides) -> JobDescription:
    base = {
        "role": "Senior Backend Engineer",
        "required_skills": ["Go", "Python", "PostgreSQL", "Kafka"],
        "preferred_skills": ["Kubernetes", "Terraform"],
        "minimum_experience": 7.0,
        "education_requirements": ["Bachelor's degree in Computer Science"],
        "responsibilities": ["a", "b", "c", "d"],
    }
    base.update(overrides)
    return JobDescription(**base)


@pytest.fixture
def expectation() -> JDExpectation:
    return next(c for c in JD_CASES if c.filename == "senior_backend.txt")


# --- corpus integrity -----------------------------------------------------


def test_every_case_has_a_corpus_file():
    for case in JD_CASES:
        assert (JD_DIR / case.filename).is_file(), f"missing {case.filename}"


def test_corpus_is_diverse_enough_to_be_meaningful():
    assert len(JD_CASES) >= 8
    # A corpus of only senior software roles would not catch the failure modes
    # that matter - juniors, non-technical roles, absent experience.
    assert any(c.min_experience == 0.0 for c in JD_CASES), "no entry-level case"
    assert any(c.experience_absent for c in JD_CASES), "no absent-experience case"
    assert any("marketing" in c.role_contains for c in JD_CASES), "no non-tech case"


def test_no_case_expects_a_skill_in_both_buckets():
    """A contradictory expectation would be unsatisfiable."""
    for case in JD_CASES:
        overlap = set(case.required_skills_include) & set(case.required_skills_exclude)
        assert not overlap, f"{case.filename} contradicts itself: {overlap}"


# --- scorer behaviour -----------------------------------------------------


def test_perfect_extraction_scores_100(expectation):
    assert evaluate_case(_jd(), expectation).score == 100.0


def test_wrong_experience_is_penalised(expectation):
    result = evaluate_case(_jd(minimum_experience=3.0), expectation)
    assert result.score < 100.0
    assert any(f.name == "experience" for f in result.failures)


def test_missing_required_skill_is_penalised(expectation):
    result = evaluate_case(_jd(required_skills=["Go"]), expectation)
    assert any(f.name == "required_skills" for f in result.failures)


def test_preferred_skill_leaking_into_required_is_caught(expectation):
    """The failure mode that actually distorts candidate scores."""
    leaked = _jd(required_skills=["Go", "Python", "PostgreSQL", "Kafka", "Kubernetes"])
    result = evaluate_case(leaked, expectation)
    assert any(f.name == "bucket_split" for f in result.failures)


def test_absent_experience_expects_null():
    case = next(c for c in JD_CASES if c.experience_absent)
    parsed = _jd(minimum_experience=None)
    experience = next(
        f for f in evaluate_case(parsed, case).fields if f.name == "experience"
    )
    assert experience.passed


def test_inventing_experience_when_none_stated_fails():
    """Hallucinating a number is worse than returning null."""
    case = next(c for c in JD_CASES if c.experience_absent)
    parsed = _jd(minimum_experience=2.0)
    experience = next(
        f for f in evaluate_case(parsed, case).fields if f.name == "experience"
    )
    assert not experience.passed


def test_role_matching_is_lenient_about_phrasing(expectation):
    """"Backend Engineer" and "Senior Backend Engineer" are both correct."""
    for role in ["Backend Engineer", "Senior Backend Engineer", "backend engineer II"]:
        role_result = next(
            f for f in evaluate_case(_jd(role=role), expectation).fields
            if f.name == "role"
        )
        assert role_result.passed, role


def test_skill_matching_uses_pipeline_normalisation(expectation):
    """"PostgreSQL" must satisfy an expectation written as "postgres"."""
    result = evaluate_case(
        _jd(required_skills=["Go", "Python", "Postgres", "Kafka"]), expectation
    )
    assert not any(f.name == "required_skills" for f in result.failures)


def test_thin_responsibilities_are_penalised(expectation):
    result = evaluate_case(_jd(responsibilities=["only one"]), expectation)
    assert any(f.name == "responsibilities" for f in result.failures)


def test_experience_and_buckets_outweigh_cosmetic_fields(expectation):
    """They feed the scorer; a thin responsibilities list does not."""
    wrong_experience = evaluate_case(_jd(minimum_experience=1.0), expectation).score
    thin_responsibilities = evaluate_case(
        _jd(responsibilities=["one"]), expectation
    ).score
    assert wrong_experience < thin_responsibilities


def test_failures_are_reported_with_detail(expectation):
    result = evaluate_case(_jd(minimum_experience=99.0), expectation)
    failure = next(f for f in result.failures if f.name == "experience")
    assert "99" in failure.detail and "7" in failure.detail
