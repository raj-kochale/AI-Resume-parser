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

JD_EXTRACT_VERSION = "jd-extract@3"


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

minimum_experience - distinguish these two cases, they are not the same:
  - The job states no experience is needed ("no prior experience required",
    "fresher friendly", "entry level", "0-2 years") -> return 0
  - The job never discusses years of experience at all -> return null
  Return the lower bound when a range is given ("3-5 years" -> 3), and read
  prose as carefully as bullets ("a good five years or so" -> 5).

Skills stated anywhere count, including inside prose sentences rather than
bullet lists. Put "must have" / "required" items in required_skills and
"nice to have" / "preferred" / "bonus" items in preferred_skills - never both.

If information for a list is missing, return an empty list.
Do not invent information.
"""

    user_prompt = f"""
    Analyze the following job description.
    {job_description}
"""
    return system_prompt, user_prompt
