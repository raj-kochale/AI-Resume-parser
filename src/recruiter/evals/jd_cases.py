"""Labelled expectations for the job-description corpus.

Assertions are deliberately *loose* where the answer is genuinely open and
*exact* where it is not:

  - `role_contains`      substring, lowercased. "Senior Backend Engineer" and
                         "Backend Engineer" are both defensible extractions;
                         demanding one exact string would measure phrasing, not
                         comprehension.
  - `min_experience`     exact. A JD saying "at least 7 years" has one correct
                         answer, and this field feeds arithmetic in the scorer,
                         so a wrong value is worse than a missing one.
  - `*_skills_include`   subset. The model may legitimately find more skills
                         than listed; it must not miss these.
  - `*_skills_exclude`   must NOT appear in that bucket. This is what catches
                         required/preferred confusion, which is the failure mode
                         that actually distorts scoring.
  - `min_responsibilities` a floor, since the true count is a judgement call.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class JDExpectation:
    """What a correct extraction of one job description looks like."""

    filename: str
    role_contains: list[str]
    min_experience: float | None
    #: True when the JD genuinely states no experience requirement, so `None`
    #: is the correct answer rather than a failure to find one.
    experience_absent: bool = False
    required_skills_include: list[str] = field(default_factory=list)
    required_skills_exclude: list[str] = field(default_factory=list)
    preferred_skills_include: list[str] = field(default_factory=list)
    education_includes: list[str] = field(default_factory=list)
    min_responsibilities: int = 3


JD_CASES: tuple[JDExpectation, ...] = (
    JDExpectation(
        filename="senior_backend.txt",
        role_contains=["backend"],
        min_experience=7.0,
        required_skills_include=["go", "python", "postgres", "kafka"],
        # Fintech is explicitly under "Nice to have" - landing it in required
        # would wrongly penalise every candidate without payments experience.
        required_skills_exclude=["kubernetes", "terraform", "grpc", "fintech"],
        preferred_skills_include=["kubernetes", "terraform"],
        education_includes=["computer science"],
        min_responsibilities=4,
    ),
    JDExpectation(
        filename="junior_frontend.txt",
        role_contains=["frontend", "front-end", "front end"],
        # "No prior full-time experience is required" -> 0, not null.
        min_experience=0.0,
        required_skills_include=["javascript", "react", "git"],
        required_skills_exclude=["typescript", "tailwind"],
        preferred_skills_include=["typescript", "tailwind"],
        education_includes=["bachelor"],
        min_responsibilities=3,
    ),
    JDExpectation(
        filename="no_experience_stated.txt",
        role_contains=["qa", "quality", "automation", "test"],
        # The JD names no number anywhere. Inventing one is a hallucination.
        min_experience=None,
        experience_absent=True,
        required_skills_include=["python", "selenium"],
        required_skills_exclude=["jmeter", "istqb"],
        preferred_skills_include=["ci/cd", "jmeter", "istqb", "github actions"],
        education_includes=["computer science"],
        min_responsibilities=4,
    ),
    JDExpectation(
        filename="marketing_manager.txt",
        role_contains=["marketing"],
        min_experience=4.0,
        # Non-technical role: the extractor must not force a software reading.
        required_skills_include=["meta ads", "google ads", "excel"],
        required_skills_exclude=["sql", "shopify"],
        preferred_skills_include=["sql", "shopify"],
        education_includes=["mba", "bachelor"],
        min_responsibilities=4,
    ),
    JDExpectation(
        filename="terse_minimal.txt",
        role_contains=["android"],
        min_experience=3.0,
        required_skills_include=["kotlin", "jetpack compose"],
        required_skills_exclude=["flutter"],
        preferred_skills_include=["flutter"],
        education_includes=["btech", "be", "bachelor"],
        # One line of prose; demanding many responsibilities would be unfair.
        min_responsibilities=0,
    ),
    JDExpectation(
        filename="prose_unstructured.txt",
        role_contains=["data engineer"],
        # "a good five years or so" - stated in prose, not as a bullet.
        min_experience=5.0,
        required_skills_include=["python", "spark", "airflow", "snowflake", "sql"],
        required_skills_exclude=["dbt", "kafka"],
        preferred_skills_include=["dbt", "kafka"],
        education_includes=["computer science", "bachelor"],
        min_responsibilities=3,
    ),
    JDExpectation(
        filename="ml_phd_research.txt",
        role_contains=["research", "scientist", "machine learning"],
        min_experience=3.0,
        required_skills_include=["pytorch", "transformer"],
        required_skills_exclude=["cuda", "jax"],
        preferred_skills_include=["cuda", "jax"],
        education_includes=["phd"],
        min_responsibilities=4,
    ),
    JDExpectation(
        filename="devops_sre.txt",
        role_contains=["site reliability", "sre"],
        min_experience=5.0,
        required_skills_include=["kubernetes", "terraform", "aws", "prometheus"],
        required_skills_exclude=["istio", "go", "cka"],
        preferred_skills_include=["istio", "go"],
        education_includes=["computer science", "engineering"],
        min_responsibilities=4,
    ),
)
