"""Model contract tests.

These lock the schema the prompts are built against. If a field is renamed or
made optional, `model_json_schema()` changes, the prompt changes, and every
stored score becomes incomparable with new ones. That should fail loudly.
"""

from recruiter.domain.models import (
    Experience,
    JobDescription,
    MatchResult,
    Resume,
    jobD,
)


def test_job_description_fields_are_frozen_contract():
    assert list(JobDescription.model_fields) == [
        "role",
        "required_skills",
        "preferred_skills",
        "minimum_experience",
        "education_requirements",
        "responsibilities",
    ]


def test_job_description_list_fields_stay_required():
    """Required-ness is part of the prompt contract, not an accident."""
    for name in ("required_skills", "preferred_skills", "responsibilities"):
        assert JobDescription.model_fields[name].is_required()


def test_jobd_alias_preserved_for_backwards_compatibility():
    assert jobD is JobDescription


def test_resume_defaults_allow_empty_construction():
    empty = Resume()
    assert empty.name is None
    assert empty.skills == []
    assert empty.experiences == []


def test_experience_defaults():
    assert Experience().skills_used == []


def test_match_result_original_fields_unchanged():
    result = MatchResult(score=75.0, details="ok")
    assert result.score == 75.0
    assert result.details == "ok"


def test_match_result_additive_fields_are_optional():
    """New explainability fields must never break an old-shaped payload."""
    result = MatchResult(score=50.0, details="d")
    assert result.candidate_name is None
    assert result.matching_skills == []
    assert result.llm_score is None
    assert result.rule_score is None


def test_match_result_rejects_out_of_range_score():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        MatchResult(score=150.0, details="d")
    with pytest.raises(ValidationError):
        MatchResult(score=-1.0, details="d")


def test_resume_round_trips_through_json():
    original = Resume(name="A", skills=["Python"], total_experience_years=2.0)
    assert Resume.model_validate_json(original.model_dump_json()) == original
