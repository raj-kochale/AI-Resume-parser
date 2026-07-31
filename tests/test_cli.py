"""CLI tests.

The provider is patched out, so these exercise argument handling, exit codes
and rendering without a single network call.
"""

import json
from pathlib import Path

import pytest

from recruiter import cli
from recruiter.domain.models import MatchExplanation, Resume
from recruiter.ports.llm import LLMUsage
from recruiter.services.pipeline import ScreeningReport


class StubProvider:
    name = "stub"

    def __init__(self, *_args, **_kwargs) -> None:
        self.n = 0

    def complete_json(self, *, system_prompt, user_prompt, response_model):
        self.n += 1
        usage = LLMUsage(provider="stub", model="stub", prompt_tokens=5)
        if response_model.__name__ == "JobDescription":
            return (
                response_model(
                    role="Software Development Engineer",
                    required_skills=["Python"],
                    preferred_skills=["AWS"],
                    minimum_experience=2.0,
                    education_requirements=["BS"],
                    responsibilities=["build"],
                ),
                usage,
            )
        if response_model is Resume:
            # Decreasing skill coverage -> decreasing deterministic score.
            skills = ["Python", "AWS"][: max(1, 3 - self.n)]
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


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch) -> Path:
    from docx import Document

    jd = tmp_path / "jd.txt"
    jd.write_text("We need a Python engineer with 2 years experience.", encoding="utf-8")

    folder = tmp_path / "resumes"
    folder.mkdir()
    for i in range(3):
        doc = Document()
        doc.add_paragraph(f"Candidate {i} - Python engineer with listed experience")
        doc.save(folder / f"c{i}.docx")

    monkeypatch.setattr(cli, "GroqProvider", StubProvider)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_happy_path_exits_zero(workspace, capsys):
    code = cli.main(["--jd", "jd.txt", "--resumes", "resumes", "--log-level", "ERROR"])
    assert code == 0
    assert "SCREENING REPORT" in capsys.readouterr().out


def test_report_shows_all_scored_candidates(workspace, capsys):
    cli.main(["--jd", "jd.txt", "--resumes", "resumes", "--log-level", "ERROR"])
    assert "scored 3" in capsys.readouterr().out


def test_json_output_is_valid_and_ranked(workspace, capsys):
    cli.main(
        ["--jd", "jd.txt", "--resumes", "resumes", "--json", "--log-level", "ERROR"]
    )
    payload = json.loads(capsys.readouterr().out)
    scores = [r["score"] for r in payload["results"]]
    assert scores == sorted(scores, reverse=True)
    assert payload["job_role"] == "Software Development Engineer"


def test_scores_are_deterministic_not_model_supplied(workspace, capsys):
    """Every reported score comes from the scorer; none from the model."""
    cli.main(
        ["--jd", "jd.txt", "--resumes", "resumes", "--json", "--log-level", "ERROR"]
    )
    payload = json.loads(capsys.readouterr().out)
    for row in payload["results"]:
        assert row["score"] == row["rule_score"]
        assert row["llm_score"] is None


def test_no_explain_skips_the_llm_without_changing_scores(workspace, capsys):
    cli.main(
        ["--jd", "jd.txt", "--resumes", "resumes", "--json", "--log-level", "ERROR"]
    )
    with_explain = [r["score"] for r in json.loads(capsys.readouterr().out)["results"]]

    cli.main(
        [
            "--jd", "jd.txt", "--resumes", "resumes",
            "--json", "--no-explain", "--log-level", "ERROR",
        ]
    )
    without = [r["score"] for r in json.loads(capsys.readouterr().out)["results"]]
    assert with_explain == without


def test_deprecated_no_rules_flag_still_accepted(workspace, capsys):
    """Removing a flag outright would break existing scripts."""
    code = cli.main(
        [
            "--jd", "jd.txt", "--resumes", "resumes",
            "--no-rules", "--log-level", "ERROR",
        ]
    )
    assert code == 0
    assert "no longer does anything" in capsys.readouterr().err


def test_missing_jd_file_exits_two(workspace, capsys):
    code = cli.main(["--jd", "nope.txt", "--resumes", "resumes"])
    assert code == 2
    assert "not found" in capsys.readouterr().err


def test_empty_resume_folder_exits_two(workspace, tmp_path: Path, capsys):
    (tmp_path / "empty").mkdir()
    code = cli.main(["--jd", "jd.txt", "--resumes", "empty"])
    assert code == 2
    assert "No .pdf/.docx resumes" in capsys.readouterr().err


def test_missing_resume_folder_exits_two(workspace, capsys):
    code = cli.main(["--jd", "jd.txt", "--resumes", "absent"])
    assert code == 2


def test_render_handles_a_report_with_no_results(capsys):
    """Nothing scored must render cleanly, not raise."""
    cli.render(ScreeningReport(job_role="X"), top=2, bottom=2)
    assert "scored 0" in capsys.readouterr().out


def test_render_lists_failures(capsys):
    from recruiter.services.pipeline import FailedCandidate

    report = ScreeningReport(job_role="X")
    report.failures.append(
        FailedCandidate(filename="bad.pdf", stage="read", error="scanned")
    )
    cli.render(report, top=2, bottom=2)
    out = capsys.readouterr().out
    assert "FAILED" in out
    assert "bad.pdf" in out
