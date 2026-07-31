"""Turn raw resume text into a `Resume`.

This is the function the original script called at line 247 but never defined:

    parsed_resume = parsed_resume(resume_text)  # NameError

Two things are added beyond a straight implementation, both cheap and both
things the original had no place to put:

  - Truncation at a line boundary, so an unusually long resume degrades
    gracefully instead of being rejected by the provider's context limit.
  - A post-validation sanity pass on `total_experience_years`, because it is the
    single field the model is most prone to inflating, and it feeds directly
    into the deterministic score.
"""

import logging

from recruiter.domain.errors import ExtractionError
from recruiter.domain.models import Resume
from recruiter.ports.llm import LLMProvider, LLMUsage
from recruiter.prompts.resume_extract import (
    RESUME_EXTRACT_VERSION,
    build_resume_prompts,
)

logger = logging.getLogger(__name__)

#: Rough character ceiling on resume text sent to the model. ~4 chars/token, so
#: this is ~15k tokens - generous for a resume, safely inside context limits.
MAX_RESUME_CHARS = 60_000

#: No human has this much professional experience. A model that returns more has
#: misread a date, usually a graduation year.
MAX_PLAUSIBLE_YEARS = 60.0


def _truncate(text: str, limit: int = MAX_RESUME_CHARS) -> str:
    """Cut to `limit` chars at the last line break, never mid-line."""
    if len(text) <= limit:
        return text
    head = text[:limit]
    cut = head.rfind("\n")
    return head[: cut if cut > limit // 2 else limit]


def parse_resume(
    resume_text: str,
    provider: LLMProvider,
) -> tuple[Resume, LLMUsage]:
    """Extract structured fields from resume text.

    Args:
        resume_text: plain text, typically from `adapters.readers.read_resume`.
        provider: any `LLMProvider`.

    Returns:
        The parsed `Resume` and the token usage it cost.

    Raises:
        ExtractionError: the text was empty or whitespace.
    """
    if not resume_text.strip():
        raise ExtractionError("resume_text is empty - nothing to parse")

    text = _truncate(resume_text)
    if len(text) < len(resume_text):
        logger.warning(
            "resume.truncated original=%d sent=%d", len(resume_text), len(text)
        )

    system_prompt, user_prompt = build_resume_prompts(text)
    resume, usage = provider.complete_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_model=Resume,
    )

    resume = _sanity_check(resume)

    logger.info(
        "resume.parsed prompt_version=%s name=%r skills=%d years=%s tokens=%d",
        RESUME_EXTRACT_VERSION,
        resume.name,
        len(resume.skills),
        resume.total_experience_years,
        usage.total_tokens,
    )
    return resume, usage


def _sanity_check(resume: Resume) -> Resume:
    """Clamp values the model is known to get wrong.

    Returns a copy; the original is left untouched so the raw model output stays
    available for audit.
    """
    years = resume.total_experience_years
    if years is None:
        return resume
    if years < 0 or years > MAX_PLAUSIBLE_YEARS:
        logger.warning(
            "resume.implausible_experience value=%s -> null (name=%r)",
            years,
            resume.name,
        )
        return resume.model_copy(update={"total_experience_years": None})
    return resume
