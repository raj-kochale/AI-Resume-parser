"""Labelled corpus for measuring semantic-search accuracy.

Twelve synthetic candidates across distinct specialisations and seniorities, and
a set of recruiter queries each tagged with the candidates a recruiter would
actually consider a hit. Synthetic rather than the real resumes on purpose:
accuracy needs ground truth, and here the relevant set is knowable by
construction rather than argued over.

Relevance is defined conservatively - a candidate is "relevant" to a query only
if they match its specialisation *and* satisfy any stated experience floor. A
right-skills-but-too-junior candidate is a near-miss the ranker should surface
low, not a hit, so it is left out of the relevant set.
"""

from dataclasses import dataclass, field

from recruiter.domain.models import Experience, Resume


def _c(role: str, skills: list[str], years: float) -> Resume:
    return Resume(
        skills=skills,
        total_experience_years=years,
        experiences=[Experience(role=role)],
    )


SEARCH_CANDIDATES: dict[str, Resume] = {
    # backend
    "backend_sr": _c("Backend Engineer",
                     ["Python", "Django", "PostgreSQL", "Docker", "REST APIs"], 6),
    "backend_mid": _c("Backend Developer",
                      ["Python", "Flask", "Docker", "Redis"], 3),
    "python_jr": _c("Junior Software Developer", ["Python", "Docker", "Git"], 1),
    # cloud / infra
    "cloud_sr": _c("Cloud Engineer",
                   ["AWS", "Kubernetes", "Terraform", "Docker", "CI/CD"], 7),
    "devops_mid": _c("DevOps Engineer", ["AWS", "Docker", "Jenkins", "Linux"], 4),
    "sre": _c("Site Reliability Engineer",
              ["Kubernetes", "Prometheus", "Go", "AWS"], 5),
    # data / ml
    "ml_eng": _c("Machine Learning Engineer",
                 ["Python", "PyTorch", "TensorFlow", "NLP"], 4),
    "data_eng": _c("Data Engineer",
                   ["Python", "Spark", "Airflow", "SQL", "Snowflake"], 5),
    # frontend
    "frontend_sr": _c("Frontend Engineer",
                      ["React", "TypeScript", "CSS", "Next.js"], 6),
    "frontend_jr": _c("Frontend Developer", ["React", "JavaScript", "HTML"], 2),
    # other specialisations
    "android": _c("Android Developer",
                  ["Kotlin", "Android", "Jetpack Compose"], 3),
    "qa": _c("QA Automation Engineer", ["Selenium", "Python", "Playwright"], 4),
}


@dataclass(frozen=True, slots=True)
class SearchQuery:
    query: str
    relevant: frozenset[str]
    note: str = ""


SEARCH_QUERIES: tuple[SearchQuery, ...] = (
    SearchQuery(
        "Python developer with Docker",
        frozenset({"backend_sr", "backend_mid", "python_jr"}),
        note="Python + Docker developers; cloud folk have Docker but are infra",
    ),
    SearchQuery(
        "Cloud engineer with 5 years",
        frozenset({"cloud_sr", "sre"}),
        note="cloud specialisation AND >= 5y; devops_mid at 4y is a near-miss",
    ),
    SearchQuery(
        "React frontend developer",
        frozenset({"frontend_sr", "frontend_jr"}),
    ),
    SearchQuery(
        "Machine learning engineer with PyTorch",
        frozenset({"ml_eng"}),
    ),
    SearchQuery(
        "Kubernetes and AWS infrastructure",
        frozenset({"cloud_sr", "sre", "devops_mid"}),
    ),
    SearchQuery(
        "Data engineer with Spark and Airflow",
        frozenset({"data_eng"}),
    ),
    SearchQuery(
        "Android mobile developer",
        frozenset({"android"}),
    ),
)
