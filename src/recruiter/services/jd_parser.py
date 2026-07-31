"""Turn free-text job descriptions into `JobDescription`.

Extracted from the original module-level block. Behaviour is unchanged - same
prompt, same model, same schema - but it is now a function that takes its
dependencies as arguments instead of code that fires an API call on import.
"""

import logging

from recruiter.domain.models import JobDescription
from recruiter.ports.llm import LLMProvider, LLMUsage
from recruiter.prompts.jd_extract import JD_EXTRACT_VERSION, build_jd_prompts

logger = logging.getLogger(__name__)


def parse_job_description(
    job_description: str,
    provider: LLMProvider,
) -> tuple[JobDescription, LLMUsage]:
    """Extract structured fields from a job description.

    Args:
        job_description: raw JD text.
        provider: any `LLMProvider`. Injected so tests can use a fake.

    Returns:
        The parsed `JobDescription` and the token usage it cost.
    """
    if not job_description.strip():
        raise ValueError("job_description is empty")

    system_prompt, user_prompt = build_jd_prompts(job_description)
    job, usage = provider.complete_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_model=JobDescription,
    )
    logger.info(
        "jd.parsed prompt_version=%s role=%r required=%d tokens=%d",
        JD_EXTRACT_VERSION,
        job.role,
        len(job.required_skills),
        usage.total_tokens,
    )
    return job, usage
