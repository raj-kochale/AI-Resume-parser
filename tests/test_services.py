"""Service layer tests. The LLM is always a fake."""

import pytest

from recruiter.domain.errors import ExtractionError
from recruiter.domain.models import JobDescription, MatchResult, Resume
from recruiter.services import (
    final_score,
    parse_job_description,
    parse_resume,
    score_match,
)
from tests.conftest import FakeProvider


# --- jd_parser ------------------------------------------------------------


def test_parse_job_description(job):
    provider = FakeProvider([job.model_dump()])
    parsed, usage = parse_job_description("Some JD text", provider)
    assert parsed.role == job.role
    assert usage.total_tokens == 15


def test_parse_job_description_rejects_empty():
    with pytest.raises(ValueError, match="empty"):
        parse_job_description("   ", FakeProvider())


# --- resume_parser --------------------------------------------------------


def test_parse_resume_exists_and_returns_a_resume():
    """Regression: the original called this function but never defined it."""
    provider = FakeProvider([{"name": "Asha", "skills": ["Python"]}])
    parsed, _ = parse_resume("Asha - Python developer", provider)
    assert isinstance(parsed, Resume)
    assert parsed.name == "Asha"


def test_parse_resume_rejects_empty_text():
    with pytest.raises(ExtractionError):
        parse_resume("   ", FakeProvider())


def test_parse_resume_prompt_delimits_untrusted_text():
    provider = FakeProvider([{"name": "A"}])
    parse_resume("resume body", provider)
    system_prompt, user_prompt, _ = provider.calls[0]
    assert "untrusted DATA" in system_prompt
    assert "BEGIN_RESUME_TEXT" in user_prompt


def test_parse_resume_clamps_implausible_experience():
    """A graduation year misread as a duration must not reach the score."""
    provider = FakeProvider([{"name": "A", "total_experience_years": 2019.0}])
    parsed, _ = parse_resume("text", provider)
    assert parsed.total_experience_years is None


def test_parse_resume_keeps_plausible_experience():
    provider = FakeProvider([{"name": "A", "total_experience_years": 7.0}])
    parsed, _ = parse_resume("text", provider)
    assert parsed.total_experience_years == 7.0


def test_parse_resume_truncates_oversized_input():
    from recruiter.services.resume_parser import MAX_RESUME_CHARS

    provider = FakeProvider([{"name": "A"}])
    parse_resume("line\n" * 40_000, provider)
    _, user_prompt, _ = provider.calls[0]
    assert len(user_prompt) < MAX_RESUME_CHARS + 2_000


# --- matcher --------------------------------------------------------------


def test_score_match_blends_llm_and_rules(job, resume, match_payload):
    provider = FakeProvider([match_payload])
    result, _ = score_match(job, resume, provider)
    assert result.llm_score == 80.0
    assert result.rule_score is not None
    expected = round(0.6 * result.llm_score + 0.4 * result.rule_score, 2)
    assert result.score == expected


def test_score_match_without_rules_is_raw_model_score(job, resume, match_payload):
    provider = FakeProvider([match_payload])
    result, _ = score_match(job, resume, provider, use_rules=False)
    assert result.score == 80.0
    assert result.rule_score is None


def test_score_match_backfills_skills_the_model_omitted(job, resume, match_payload):
    provider = FakeProvider([match_payload])  # payload has no skill lists
    result, _ = score_match(job, resume, provider)
    assert result.matching_skills, "should fall back to deterministic lists"


def test_score_match_puts_job_in_system_prompt_for_prefix_caching(
    job, resume, match_payload
):
    """The job block is identical across a screening; it must be the prefix."""
    provider = FakeProvider([match_payload])
    score_match(job, resume, provider)
    system_prompt, user_prompt, _ = provider.calls[0]
    assert "JOB DESCRIPTION" in system_prompt
    assert "BEGIN_CANDIDATE_DATA" in user_prompt
    assert "JOB DESCRIPTION" not in user_prompt


def test_score_match_prompt_warns_against_injection(job, resume, match_payload):
    provider = FakeProvider([match_payload])
    score_match(job, resume, provider)
    system_prompt, _, _ = provider.calls[0]
    assert "untrusted DATA" in system_prompt
    assert "score 100" in system_prompt


def test_score_match_resume_payload_omits_untouched_defaults(
    job, resume, match_payload
):
    """Efficiency: an empty certifications/projects list shouldn't cost tokens
    to spell out as "[]" on every candidate - it's the model's own default."""
    provider = FakeProvider([match_payload])
    score_match(job, resume, provider)
    _, user_prompt, _ = provider.calls[0]
    assert "certifications" not in user_prompt
    assert "projects" not in user_prompt
    # populated fields must still be present
    assert resume.name in user_prompt
    for skill in resume.skills:
        assert skill in user_prompt


def test_final_score_alias_returns_a_result(job, resume, match_payload):
    """Regression: the original final_score built a prompt and returned None."""
    provider = FakeProvider([match_payload])
    result, _ = final_score(job, resume, provider)
    assert isinstance(result, MatchResult)
    assert result.score is not None
