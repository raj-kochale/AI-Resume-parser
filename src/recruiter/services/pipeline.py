"""Batch screening: many resumes against one job.

Rewritten from the original `for filepath in resume_folder.iterdir()` loop,
which had four defects:

  1. The top-2 / bottom-2 reporting block sat *inside* the loop, so it printed a
     partial leaderboard on every single iteration.
  2. `print(candidate["details"])` sat outside its own inner loop and used the
     leaked loop variable, so it always printed the last candidate's details
     regardless of which list had just been shown.
  3. `time.sleep(5)` twice per resume - unconditional, whether or not the
     provider was anywhere near throttling.
  4. No error handling: one unreadable PDF aborted the batch and discarded every
     result already paid for.

Reporting is now separated from computation entirely: this module returns data,
and the caller decides how to display it.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

from recruiter.adapters.readers import (
    ReaderRegistry,
    default_registry,
    supported_suffixes,
)
from recruiter.domain.errors import RecruiterError
from recruiter.domain.models import JobDescription, MatchResult, Resume
from recruiter.ports.embeddings import EmbeddingProvider
from recruiter.ports.llm import LLMProvider
from recruiter.services.matcher import score_match
from recruiter.services.resume_parser import parse_resume

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class CandidateResult:
    """One successfully scored candidate."""

    filename: str
    match: MatchResult
    resume: Resume

    @property
    def score(self) -> float:
        return self.match.score

    @property
    def name(self) -> str:
        """Best available display name: model-extracted, else the filename."""
        return self.match.candidate_name or self.resume.name or self.filename


@dataclass(slots=True)
class FailedCandidate:
    """One resume that could not be processed, and why."""

    filename: str
    stage: str
    error: str


@dataclass(slots=True)
class ScreeningReport:
    """Outcome of a batch screening run."""

    job_role: str
    results: list[CandidateResult] = field(default_factory=list)
    failures: list[FailedCandidate] = field(default_factory=list)
    total_tokens: int = 0

    @property
    def processed(self) -> int:
        return len(self.results) + len(self.failures)

    def ranked(self) -> list[CandidateResult]:
        """All results, best first. Sorted once, here - not inside a loop."""
        return sorted(self.results, key=lambda c: c.score, reverse=True)

    def top(self, n: int = 2) -> list[CandidateResult]:
        return self.ranked()[:n]

    def bottom(self, n: int = 2) -> list[CandidateResult]:
        """Worst n, worst first.

        Note this legitimately overlaps `top()` when the batch has `2n` or fewer
        results - with three candidates, someone is both 2nd best and 2nd worst.
        That is a true statement about the data, so it is not suppressed here;
        deciding whether showing both lists is *useful* is a presentation
        concern, and `cli.render` skips the second list when it would overlap.
        The original code had no such guard at either layer and reported a lone
        candidate as simultaneously best and worst.
        """
        ranked = self.ranked()
        if len(ranked) <= n:
            return list(reversed(ranked))
        return list(reversed(ranked[-n:]))


def discover_resumes(folder: Path) -> list[Path]:
    """Return supported resume files in `folder`, sorted for stable ordering."""
    if not folder.is_dir():
        raise RecruiterError(f"Resume folder not found: {folder}")
    allowed = set(supported_suffixes())
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in allowed)


def screen_resumes(
    job: JobDescription,
    resume_paths: list[Path],
    provider: LLMProvider,
    *,
    use_rules: bool = True,
    embedder: EmbeddingProvider | None = None,
    registry: ReaderRegistry | None = None,
    explain: bool = True,
) -> ScreeningReport:
    """Score every resume against `job`, isolating per-file failures.

    A failure on one resume is recorded and the batch continues. Rate limiting
    is handled inside the provider's token bucket, so there are no sleeps here.

    `embedder` is optional and defaults to None (string matching only). When
    supplied it is shared across the whole batch, so the job's requirements and
    the null baseline are embedded once rather than once per resume.

    `registry` defaults to the no-OCR reader set. Pass one built by
    `adapters.readers.build_registry(ocr=...)` to recover scanned PDFs.
    """
    report = ScreeningReport(job_role=job.role)
    readers = registry or default_registry

    for path in resume_paths:
        logger.info("screening.start file=%s", path.name)
        stage = "read"
        try:
            text = readers.read(path)

            stage = "parse"
            resume, parse_usage = parse_resume(text, provider)

            stage = "score"
            match, score_usage = score_match(
                job,
                resume,
                provider,
                use_rules=use_rules,
                embedder=embedder,
                explain=explain,
            )

            report.total_tokens += parse_usage.total_tokens + score_usage.total_tokens
            report.results.append(
                CandidateResult(filename=path.name, match=match, resume=resume)
            )
            logger.info("screening.ok file=%s score=%.1f", path.name, match.score)

        except RecruiterError as exc:
            # Expected, typed failures: unreadable file, schema never validated,
            # provider down. Record and move on.
            logger.warning(
                "screening.failed file=%s stage=%s error=%s", path.name, stage, exc
            )
            report.failures.append(
                FailedCandidate(filename=path.name, stage=stage, error=str(exc))
            )
        except Exception as exc:  # noqa: BLE001 - batch must survive anything
            logger.exception("screening.crashed file=%s stage=%s", path.name, stage)
            report.failures.append(
                FailedCandidate(
                    filename=path.name,
                    stage=stage,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    logger.info(
        "screening.done ok=%d failed=%d tokens=%d",
        len(report.results),
        len(report.failures),
        report.total_tokens,
    )
    return report
