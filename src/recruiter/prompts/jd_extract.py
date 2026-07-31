"""Job-description extraction prompt.

Instructional text is preserved verbatim from the original working script - it
produced valid output against the live model, so it is not being "improved" on
a hunch. The only content change is the schema block: the raw
`model_json_schema()` dump was measured at 64% of this prompt's tokens, sent on
every call, for information a compact type hint conveys just as well (see
`prompts.schema_hint`). Bumped to @2 because the prompt text changed.
"""

from recruiter.domain.models import JobDescription
from recruiter.prompts.schema_hint import compact_schema

JD_EXTRACT_VERSION = "jd-extract@2"


def build_jd_prompts(job_description: str) -> tuple[str, str]:
    """Return `(system_prompt, user_prompt)` for JD extraction."""
    schema = compact_schema(JobDescription)

    system_prompt = f"""
    You are an expert HR assistant.

Your job is to analyze job descriptions and extract
structured information from them.

Return ONLY valid JSON matching this shape (types shown, not literal values):

{schema}

Fill it with actual information extracted from the job description.
If minimum experience is not mentioned, return null.
If information for a list is missing, return an empty list.
Do not invent information.
"""

    user_prompt = f"""
    Analyze the following job description.
    {job_description}
"""
    return system_prompt, user_prompt
