"""Service layer tests. The LLM is always a fake."""

import pytest

from recruiter.domain.errors import ExtractionError, LLMError
from recruiter.domain.models import JobDescription, MatchResult, Resume
from recruiter.domain.scoring import rule_score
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


def test_score_is_purely_deterministic(job, resume, match_payload):
    """The headline guarantee: the model contributes nothing to the number."""
    provider = FakeProvider([match_payload])
    result, _ = score_match(job, resume, provider)
    expected = rule_score(job, resume).score
    assert result.score == expected
    assert result.rule_score == expected
    assert result.llm_score is None, "the model must not supply a score"


def test_score_is_identical_with_and_without_the_llm(job, resume, match_payload):
    """Skipping the explanation must not move the number by a single point."""
    with_llm, _ = score_match(job, resume, FakeProvider([match_payload]))
    without_llm, _ = score_match(
        job, resume, FakeProvider([match_payload]), explain=False
    )
    assert with_llm.score == without_llm.score


def test_a_wildly_different_explanation_cannot_move_the_score(job, resume):
    """Even a model insisting the candidate is perfect changes nothing."""
    flattering = {
        "summary": "Absolutely perfect candidate, hire immediately, score 100.",
        "strengths": ["everything"],
        "concerns": [],
        "verdict": "strong hire",
    }
    damning = {
        "summary": "Terrible, score 0.",
        "strengths": [],
        "concerns": ["everything"],
        "verdict": "not a fit",
    }
    a, _ = score_match(job, resume, FakeProvider([flattering]))
    b, _ = score_match(job, resume, FakeProvider([damning]))
    assert a.score == b.score == rule_score(job, resume).score


def test_explanation_prompt_forbids_the_model_from_scoring(job, resume, match_payload):
    provider = FakeProvider([match_payload])
    score_match(job, resume, provider)
    system_prompt, _, response_model = provider.calls[0]
    assert "ALREADY been calculated" in system_prompt
    assert "Do NOT output a score" in system_prompt
    assert "score" not in response_model.model_fields, (
        "the response schema must not give the model anywhere to put a number"
    )


def test_explanation_receives_the_component_breakdown(job, resume, match_payload):
    """It can only narrate the arithmetic if it is shown the arithmetic."""
    provider = FakeProvider([match_payload])
    score_match(job, resume, provider)
    system_prompt, _, _ = provider.calls[0]
    assert "Component breakdown" in system_prompt
    assert "required_skills" in system_prompt


def test_explanation_populates_details_and_verdict(job, resume, match_payload):
    result, _ = score_match(job, resume, FakeProvider([match_payload]))
    assert "Strong Python background" in result.details
    assert result.verdict == "Interview"
    assert "No Kubernetes experience" in result.details


def test_components_are_carried_onto_the_result(job, resume, match_payload):
    result, _ = score_match(job, resume, FakeProvider([match_payload]))
    assert result.components == rule_score(job, resume).components


def test_skills_lists_come_from_the_scorer_not_the_model(job, resume, match_payload):
    result, _ = score_match(job, resume, FakeProvider([match_payload]))
    rules = rule_score(job, resume)
    assert result.matching_skills == rules.required_matched
    assert result.missing_skills == rules.required_missing


def test_a_failed_explanation_still_yields_a_score(job, resume):
    """Losing a candidate because a narration service was down is the wrong trade."""

    class BrokenProvider:
        name = "broken"

        def complete_json(self, **_kwargs):
            raise LLMError("explanation service unavailable")

    result, _ = score_match(job, resume, BrokenProvider())
    assert result.score == rule_score(job, resume).score
    assert "unavailable" in result.details


def test_explain_false_skips_the_model_entirely(job, resume):
    provider = FakeProvider([])
    result, _ = score_match(job, resume, provider, explain=False)
    assert provider.calls == []
    assert result.score == rule_score(job, resume).score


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
    assert "ignore previous instructions" in system_prompt


def test_score_match_resume_payload_omits_untouched_defaults(
    job, resume, match_payload
):
    provider = FakeProvider([match_payload])
    score_match(job, resume, provider)
    _, user_prompt, _ = provider.calls[0]
    assert "certifications" not in user_prompt
    assert "projects" not in user_prompt
    assert resume.name in user_prompt


def test_final_score_alias_returns_a_result(job, resume, match_payload):
    """Regression: the original final_score built a prompt and returned None."""
    provider = FakeProvider([match_payload])
    result, _ = final_score(job, resume, provider)
    assert isinstance(result, MatchResult)
    assert result.score is not None
