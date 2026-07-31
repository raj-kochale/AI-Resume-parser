"""Core domain models.

Moved verbatim from the original `resume_parser.py`. Field names, types and
defaults are unchanged so that JSON already produced by the LLM still
validates, and so `model_json_schema()` - which is injected into the prompts -
keeps producing the same contract the prompts were tuned against.

Deliberate non-changes:
  - `JobDescription` list fields stay *required* (no `= []` defaults) exactly as
    the original. Making them optional would alter the generated JSON schema and
    therefore the prompt. Robustness against a model that omits them belongs in
    the provider's repair loop, not in the domain contract.
  - `Resume` / `Experience` keep their original `None` and `[]` defaults.
"""

from pydantic import BaseModel, Field

__all__ = [
    "Experience",
    "JobDescription",
    "MatchResult",
    "Resume",
    "jobD",
]


class JobDescription(BaseModel):
    """Structured form of a free-text job description.

    Renamed from `jobD` (see the `jobD` alias below). Shape is identical.
    """

    role: str
    required_skills: list[str]
    preferred_skills: list[str]
    minimum_experience: float | None
    education_requirements: list[str]
    responsibilities: list[str]


#: Backwards-compatible alias for the original class name. Kept so any existing
#: import or pickle keeps working. Prefer `JobDescription` in new code.
jobD = JobDescription


class Experience(BaseModel):
    """A single role held by a candidate."""

    company: str | None = None
    role: str | None = None
    duration: str | None = None
    description: str | None = None
    skills_used: list[str] = []


class Resume(BaseModel):
    """Structured form of a candidate's resume."""

    name: str | None = None
    email: str | None = None
    phone: str | None = None

    total_experience_years: float | None = None

    skills: list[str] = []
    experiences: list[Experience] = []
    education: list[str] = []
    projects: list[str] = []
    certifications: list[str] = []


class MatchResult(BaseModel):
    """Outcome of scoring one resume against one job description.

    `score` and `details` are the original two fields and keep their exact
    meaning, so existing accessors (`result.score`, `result.details`) are
    unaffected.

    The remaining fields are *additive and optional*. They close the gap noted
    during review: the original scoring prompt asked the model for six things
    (name, matching skills, missing skills, experience met, percentage, verdict)
    but `MatchResult` could only hold two of them, so four were silently
    discarded. Optional defaults mean nothing breaks if a provider omits them.
    """

    score: float = Field(ge=0, le=100, description="Overall match percentage 0-100.")
    details: str

    candidate_name: str | None = None
    matching_skills: list[str] = []
    missing_skills: list[str] = []
    experience_met: bool | None = None
    verdict: str | None = None

    # Explainability: when the two components are blended, keep both so a
    # recruiter (or an auditor) can see whether a score came from arithmetic or
    # from model judgement. Populated by the matcher, never by the model.
    llm_score: float | None = None
    rule_score: float | None = None
