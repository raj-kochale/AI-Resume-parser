"""Shared fixtures.

No test in this suite touches the network. The LLM is always a fake, so the
suite is fast, free, deterministic, and runnable in CI without secrets.
"""

from pathlib import Path

import pytest
from docx import Document
from pydantic import BaseModel

from recruiter.config import Settings
from recruiter.domain.models import JobDescription, MatchResult, Resume
from recruiter.ports.llm import LLMUsage


class FakeProvider:
    """An `LLMProvider` that replays canned payloads.

    Records every prompt it was given so tests can assert on prompt structure
    (injection delimiters, prefix-cache ordering) without calling a model.
    """

    name = "fake"

    def __init__(self, payloads: list[dict] | None = None) -> None:
        self.payloads = list(payloads or [])
        self.calls: list[tuple[str, str, type]] = []

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
    ) -> tuple[BaseModel, LLMUsage]:
        self.calls.append((system_prompt, user_prompt, response_model))
        payload = self.payloads.pop(0) if self.payloads else {}
        usage = LLMUsage(
            provider=self.name, model="fake", prompt_tokens=10, completion_tokens=5
        )
        return response_model.model_validate(payload), usage


@pytest.fixture
def fake_provider() -> FakeProvider:
    return FakeProvider()


@pytest.fixture
def settings() -> Settings:
    """Settings that never read the real .env."""
    return Settings(
        GROQ_API_KEY="test-key",
        RECRUITER_LLM_RPS=1000,  # effectively disable pacing in tests
        RECRUITER_LLM_MAX_RETRIES=3,
    )


@pytest.fixture
def job() -> JobDescription:
    return JobDescription(
        role="Software Development Engineer",
        required_skills=[
            "Experience with at least one general-purpose programming language "
            "such as Java, Python, C++, Go",
            "Data structure implementation",
        ],
        preferred_skills=["AWS", "SQL"],
        minimum_experience=2.0,
        education_requirements=["Bachelor's in Computer Science"],
        responsibilities=["Design and build scalable services"],
    )


@pytest.fixture
def resume() -> Resume:
    return Resume(
        name="Test Candidate",
        email="test@example.com",
        skills=["Python", "Data Structures", "AWS"],
        total_experience_years=3.0,
        # Education is scored now, so a realistic candidate has to have some.
        education=["B.Tech in Computer Science"],
    )


@pytest.fixture
def match_payload() -> dict:
    """A `MatchExplanation` payload - note the absence of any score field.

    The model explains a score it was given; it does not produce one.
    """
    return {
        "summary": "Strong Python background and meets the experience bar.",
        "strengths": ["Python", "Data Structures"],
        "concerns": ["No Kubernetes experience"],
        "verdict": "Interview",
    }


@pytest.fixture
def docx_file(tmp_path: Path) -> Path:
    """A real .docx with both paragraph and table content.

    Generated rather than committed: the table matters because resumes hide
    skills there, and a fixture that only has paragraphs would let a regression
    in table extraction pass.
    """
    path = tmp_path / "candidate.docx"
    doc = Document()
    doc.add_paragraph("Jane Doe")
    doc.add_paragraph("Senior Engineer with 5 years experience")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Skills"
    table.rows[0].cells[1].text = "Python, Kubernetes"
    doc.save(path)
    return path


@pytest.fixture
def unsupported_file(tmp_path: Path) -> Path:
    path = tmp_path / "resume.txt"
    path.write_text("plain text resume", encoding="utf-8")
    return path
