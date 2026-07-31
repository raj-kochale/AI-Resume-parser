"""Versioned prompts.

Every prompt carries an explicit version string. Two reasons:

1. Cache correctness. Cache keys embed the prompt version, so bumping a prompt
   invalidates exactly the affected entries and nothing else - no TTL guessing.
2. Auditability. A stored score is only meaningful alongside the prompt that
   produced it. Hiring decisions have to be reconstructable months later.

Prompts are ordered static-content-first so that provider-side prefix caching
can take effect: when screening 200 resumes against one job, the job and the
rubric are identical every time and only the candidate block varies.
"""

from recruiter.prompts.jd_extract import JD_EXTRACT_VERSION, build_jd_prompts
from recruiter.prompts.match import MATCH_VERSION, build_match_prompts
from recruiter.prompts.resume_extract import (
    RESUME_EXTRACT_VERSION,
    build_resume_prompts,
)

__all__ = [
    "JD_EXTRACT_VERSION",
    "MATCH_VERSION",
    "RESUME_EXTRACT_VERSION",
    "build_jd_prompts",
    "build_match_prompts",
    "build_resume_prompts",
]
