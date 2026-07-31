"""Score a resume against a job description.

The score is computed entirely by `domain.scoring` - deterministic arithmetic
over normalised skills, experience and education. The LLM is called afterwards
and only to explain the result.

This is a deliberate reversal. The previous version blended 60% model opinion
with 40% arithmetic, which meant:

  - the same candidate could score differently across runs;
  - no component of the score could be traced to a rule;
  - the model was doing set intersection and numeric comparison, which code
    does exactly and models do approximately.

Now `MatchResult.score == MatchResult.rule_score`, always. Semantic similarity
still contributes, but through the deterministic path: embeddings decide whether
a requirement counts as matched, and the arithmetic does the rest.

The explanation is best-effort. If the model is unavailable the candidate is
still scored and ranked, with a generated fallback summary - losing a score
because a narration service was down would be the wrong trade.
"""

import logging

from recruiter.domain.errors import RecruiterError
from recruiter.domain.models import (
    JobDescription,
    MatchExplanation,
    MatchResult,
    Resume,
)
from recruiter.domain.scoring import RuleScore, rule_score
from recruiter.ports.embeddings import EmbeddingProvider
from recruiter.ports.llm import LLMProvider, LLMUsage
from recruiter.prompts.match import MATCH_VERSION, build_match_prompts
from recruiter.services.semantic_skills import rescue_missing_skills

logger = logging.getLogger(__name__)


def compute_score(
    job: JobDescription,
    resume: Resume,
    *,
    embedder: EmbeddingProvider | None = None,
) -> RuleScore:
    """The whole score, with no LLM involved. Pure except for the embedder.

    Semantic matching, when enabled, only decides whether a requirement counts
    as met; the arithmetic is unchanged and still deterministic given the same
    rescued set.
    """
    rules = rule_score(job, resume)

    if embedder is not None and rules.required_missing:
        rescued = rescue_missing_skills(
            rules.required_missing, resume.skills, embedder
        )
        if rescued:
            before = rules.score
            rules = rule_score(job, resume, semantic_matches=rescued)
            logger.info(
                "match.semantic_rescued count=%d score=%.1f->%.1f",
                len(rescued),
                before,
                rules.score,
            )
    return rules


def _fallback_explanation(rules: RuleScore) -> MatchExplanation:
    """Deterministic narration, used when the model is unavailable.

    Plain, honest, and clearly not model-written.
    """
    if rules.score >= 85:
        verdict = "strong hire"
    elif rules.score >= 70:
        verdict = "interview"
    elif rules.score >= 50:
        verdict = "borderline"
    else:
        verdict = "not a fit"

    return MatchExplanation(
        summary=(
            f"Scored {rules.score}% by deterministic rules. "
            f"Matched {len(rules.required_matched)} of "
            f"{len(rules.required_matched) + len(rules.required_missing)} "
            f"required skills. Explanation service unavailable."
        ),
        strengths=rules.required_matched[:5] or ["none identified"],
        concerns=rules.required_missing[:5] or ["none"],
        verdict=verdict,
    )


def explain_score(
    job: JobDescription,
    resume: Resume,
    rules: RuleScore,
    provider: LLMProvider,
) -> tuple[MatchExplanation, LLMUsage]:
    """Ask the model to narrate an already-computed score."""
    system_prompt, user_prompt = build_match_prompts(
        job=job,
        resume_json=resume.model_dump_json(exclude_defaults=True),
        rules=rules,
    )
    return provider.complete_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_model=MatchExplanation,
    )


def score_match(
    job: JobDescription,
    resume: Resume,
    provider: LLMProvider,
    *,
    use_rules: bool = True,
    embedder: EmbeddingProvider | None = None,
    explain: bool = True,
) -> tuple[MatchResult, LLMUsage]:
    """Score one resume against one job and explain the result.

    Args:
        job: the parsed job description.
        resume: the parsed candidate resume.
        provider: any `LLMProvider`, used only for the explanation.
        use_rules: retained for API compatibility. The score is always
            deterministic now, so this no longer changes the number; it is
            accepted so existing callers keep working.
        embedder: optional. Lets semantic similarity decide whether a
            requirement counts as matched.
        explain: set False to skip the LLM entirely - useful for bulk ranking,
            backfills and tests, where narration is not needed.

    Returns:
        The `MatchResult` and the token usage the explanation cost.
    """
    rules = compute_score(job, resume, embedder=embedder)
    usage = LLMUsage(provider=provider.name if explain else "none", model="none")

    if explain:
        try:
            explanation, usage = explain_score(job, resume, rules, provider)
        except RecruiterError as exc:
            logger.warning("match.explanation_failed error=%s", exc)
            explanation = _fallback_explanation(rules)
    else:
        explanation = _fallback_explanation(rules)

    details = explanation.summary
    if explanation.concerns:
        details += " Concerns: " + "; ".join(explanation.concerns)

    result = MatchResult(
        # The deterministic number, unmodified. Nothing blends into it.
        score=rules.score,
        rule_score=rules.score,
        llm_score=None,
        details=details,
        candidate_name=resume.name,
        matching_skills=rules.required_matched,
        missing_skills=rules.required_missing,
        experience_met=rules.experience_met,
        verdict=explanation.verdict,
        components=rules.components,
    )

    logger.info(
        "match.scored prompt_version=%s candidate=%r score=%.1f components=%s "
        "tokens=%d",
        MATCH_VERSION,
        result.candidate_name,
        result.score,
        rules.components,
        usage.total_tokens,
    )
    return result, usage


def final_score(
    job: JobDescription,
    resume: Resume,
    provider: LLMProvider,
) -> tuple[MatchResult, LLMUsage]:
    """Deprecated alias for `score_match`.

    Kept because the original module exposed `final_score(job, resume)`. New
    code should call `score_match`.
    """
    return score_match(job, resume, provider)
