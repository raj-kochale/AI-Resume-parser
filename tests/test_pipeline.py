"""Pipeline tests - mostly regressions for the original loop's four defects."""

from pathlib import Path

import pytest

from recruiter.domain.errors import RecruiterError
from recruiter.domain.models import MatchExplanation, MatchResult, Resume
from recruiter.ports.llm import LLMUsage
from recruiter.services.pipeline import (
    CandidateResult,
    ScreeningReport,
    discover_resumes,
    screen_resumes,
)


class ScriptedProvider:
    """Parses resumes with scripted skills, then explains (never scores).

    `skill_sets` drives the *deterministic* score: the provider no longer has
    any say in the number, so varying candidates means varying their skills.
    """

    name = "scripted"

    def __init__(
        self, skill_sets: list[list[str]], fail_on: int | None = None
    ) -> None:
        self.skill_sets = list(skill_sets)
        self.fail_on = fail_on
        self.n = 0

    def complete_json(self, *, system_prompt, user_prompt, response_model):
        self.n += 1
        if self.fail_on is not None and self.n == self.fail_on:
            raise RuntimeError("simulated provider failure")
        usage = LLMUsage(
            provider=self.name, model="x", prompt_tokens=10, completion_tokens=5
        )
        if response_model is Resume:
            skills = self.skill_sets.pop(0) if self.skill_sets else []
            return (
                Resume(
                    name=f"Cand{self.n}",
                    skills=skills,
                    total_experience_years=3.0,
                    education=["B.Tech"],
                ),
                usage,
            )
        return MatchExplanation(summary="explained", verdict="ok"), usage


#: Four candidates of clearly decreasing strength against the `job` fixture.
DESCENDING = [
    ["Python", "Data Structures", "AWS", "SQL"],
    ["Python", "Data Structures"],
    ["Python"],
    ["Excel"],
]


def _make_docx(path: Path, text: str) -> Path:
    from docx import Document

    doc = Document()
    doc.add_paragraph(text)
    doc.add_paragraph("Python engineer with relevant experience listed here")
    doc.save(path)
    return path


@pytest.fixture
def resume_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "resumes"
    folder.mkdir()
    for i in range(4):
        _make_docx(folder / f"cand{i}.docx", f"Candidate Number {i}")
    return folder


def test_discover_resumes_finds_supported_files(resume_dir: Path):
    assert len(discover_resumes(resume_dir)) == 4


def test_discover_resumes_ignores_other_files(resume_dir: Path):
    (resume_dir / "notes.txt").write_text("ignore me", encoding="utf-8")
    assert len(discover_resumes(resume_dir)) == 4


def test_discover_resumes_missing_folder(tmp_path: Path):
    with pytest.raises(RecruiterError, match="not found"):
        discover_resumes(tmp_path / "nope")


def test_screen_resumes_scores_every_file(job, resume_dir: Path):
    provider = ScriptedProvider(list(DESCENDING))
    report = screen_resumes(job, discover_resumes(resume_dir), provider)
    assert len(report.results) == 4
    assert not report.failures
    assert report.total_tokens == 4 * 2 * 15


def test_one_bad_resume_does_not_abort_the_batch(job, resume_dir: Path):
    """Regression: the original had no try/except; one failure lost everything."""
    provider = ScriptedProvider(list(DESCENDING), fail_on=3)
    report = screen_resumes(job, discover_resumes(resume_dir), provider)
    assert len(report.results) == 3
    assert len(report.failures) == 1
    assert report.processed == 4


def test_failure_records_the_stage_it_failed_at(job, resume_dir: Path):
    provider = ScriptedProvider(list(DESCENDING), fail_on=3)
    report = screen_resumes(job, discover_resumes(resume_dir), provider)
    assert report.failures[0].stage == "parse"
    assert "simulated provider failure" in report.failures[0].error


def test_ranking_is_sorted_once_and_descending(job, resume_dir: Path):
    """Regression: the original sorted inside the loop and printed each pass."""
    provider = ScriptedProvider(list(DESCENDING))
    report = screen_resumes(job, discover_resumes(resume_dir), provider)
    scores = [c.score for c in report.ranked()]
    assert scores == sorted(scores, reverse=True)


def test_top_and_bottom_do_not_overlap_on_a_full_batch(job, resume_dir: Path):
    provider = ScriptedProvider(list(DESCENDING))
    report = screen_resumes(job, discover_resumes(resume_dir), provider)
    top_names = {c.filename for c in report.top(2)}
    bottom_names = {c.filename for c in report.bottom(2)}
    assert not (top_names & bottom_names)


def test_bottom_is_worst_first(job, resume_dir: Path):
    provider = ScriptedProvider(list(DESCENDING))
    report = screen_resumes(job, discover_resumes(resume_dir), provider)
    bottom = [c.score for c in report.bottom(2)]
    assert bottom == sorted(bottom)


def test_candidate_name_falls_back_to_filename():
    result = CandidateResult(
        filename="x.pdf",
        match=MatchResult(score=1.0, details="d"),
        resume=Resume(),
    )
    assert result.name == "x.pdf"


def test_empty_report_is_safe():
    """Reporting on a batch where nothing succeeded must not raise."""
    report = ScreeningReport(job_role="X")
    assert report.ranked() == []
    assert report.top(2) == []
    assert report.bottom(2) == []
    assert report.processed == 0
