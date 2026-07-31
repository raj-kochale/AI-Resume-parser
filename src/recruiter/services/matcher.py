"""Score a resume against a job description.

Completes the original `final_score`, which built a prompt, never sent it, and
returned `None` - so the caller's `result.score` raised `AttributeError`.

The scoring is now two-stage:

  1. `domain.scoring.rule_score` - deterministic arithmetic over skills and
     experience. Free, instant, reproducible, explainable.
  2. The LLM - judgement the arithmetic cannot express (depth, relevance,
     trajectory), given the rule findings as verified evidence.

The final score is a weighted blend of the two, and both components are kept on
the result so any score can be taken apart afterwards.
"""

import logging

from recruiter.domain.models import JobDescription, MatchResult, Resume
from recruiter.domain.scoring import RuleScore, rule_score
from recruiter.ports.embeddings import EmbeddingProvider
from recruiter.ports.llm import LLMProvider, LLMUsage
from recruiter.prompts.match import MATCH_VERSION, build_match_prompts
from recruiter.services.semantic_skills import rescue_missing_skills

logger = logging.getLogger(__name__)

#: Blend weights. The LLM leads because nuance is what it is for, but the
#: deterministic component anchors it - a candidate missing every required skill
#: cannot be talked into a high score by a confident-sounding paragraph.
WEIGHT_LLM = 0.60
WEIGHT_RULE = 0.40


def score_match(
    job: JobDescription,
    resume: Resume,
    provider: LLMProvider,
    *,
    use_rules: bool = True,
    embedder: EmbeddingProvider | None = None,
) -> tuple[MatchResult, LLMUsage]:
    """Score one resume against one job.

    Args:
        job: the parsed job description.
        resume: the parsed candidate resume.
        provider: any `LLMProvider`.
        use_rules: blend in the deterministic score. Set False to get the raw
            model opinion, which is what the eval harness compares against.
        embedder: optional `EmbeddingProvider`. When supplied, requirements that
            string matching missed get a semantic second look (see
            `services.semantic_skills`). Defaults to None, which is exactly the
            previous behaviour. Can only raise a score, never lower it.

    Returns:
        The `MatchResult` and the token usage it cost.
    """
    rules: RuleScore | None = None
    if use_rules:
        rules = rule_score(job, resume)
        if embedder is not None and rules.required_missing:
            # Only the residue string matching could not resolve.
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

    # Compact, not pretty-printed: whitespace formatting costs tokens on every
    # call and buys the model nothing it can't parse from compact JSON.
    # `exclude_defaults` (not just `exclude_none`) drops fields still at their
    # untouched default (None, [], ...) rather than spelling out "null" or "[]"
    # for every field the parser found nothing in - a resume with no listed
    # certifications shouldn't cost tokens to say so.
    system_prompt, user_prompt = build_match_prompts(
        job=job,
        resume_json=resume.model_dump_json(exclude_defaults=True),
        rules=rules,
    )
    result, usage = provider.complete_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_model=MatchResult,
    )

    llm_only = result.score
    if rules is not None:
        blended = round(WEIGHT_LLM * llm_only + WEIGHT_RULE * rules.score, 2)
        result = result.model_copy(
            update={
                "score": blended,
                "llm_score": llm_only,
                "rule_score": rules.score,
                # Fall back to deterministic lists when the model omitted them.
                "matching_skills": result.matching_skills or rules.required_matched,
                "missing_skills": result.missing_skills or rules.required_missing,
                "experience_met": (
                    rules.experience_met
                    if result.experience_met is None
                    else result.experience_met
                ),
            }
        )
    else:
        result = result.model_copy(update={"llm_score": llm_only})

    logger.info(
        "match.scored prompt_version=%s candidate=%r score=%.1f "
        "(llm=%.1f rule=%s) tokens=%d",
        MATCH_VERSION,
        result.candidate_name,
        result.score,
        llm_only,
        f"{rules.score:.1f}" if rules else "off",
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
