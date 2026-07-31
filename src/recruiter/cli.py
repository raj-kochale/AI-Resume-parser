"""Command-line entrypoint.

Presentation only. All computation lives in `services.pipeline`, which returns
data; this module decides how to print it. That separation is what makes the
same pipeline reusable from an HTTP handler later without dragging `print`
statements into it.
"""

import argparse
import json
import sys
from pathlib import Path

from recruiter.adapters.llm import GroqProvider
from recruiter.config import get_settings
from recruiter.domain.errors import RecruiterError
from recruiter.observability import setup_logging
from recruiter.services.jd_parser import parse_job_description
from recruiter.services.pipeline import (
    ScreeningReport,
    discover_resumes,
    screen_resumes,
)

DEFAULT_JD = Path("data/sample_jd.txt")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="recruiter",
        description="Screen resumes against a job description.",
    )
    parser.add_argument(
        "--jd",
        type=Path,
        default=DEFAULT_JD,
        help=f"Job description text file (default: {DEFAULT_JD})",
    )
    parser.add_argument(
        "--resumes",
        type=Path,
        default=None,
        help="Folder of .pdf/.docx resumes (default: RECRUITER_RESUME_DIR)",
    )
    parser.add_argument("--top", type=int, default=2, help="How many top candidates")
    parser.add_argument(
        "--bottom", type=int, default=2, help="How many lowest candidates"
    )
    parser.add_argument(
        "--no-explain",
        action="store_true",
        help=(
            "Skip the LLM explanation. Scores are unaffected - they are always "
            "deterministic - so this is pure speed for bulk ranking."
        ),
    )
    parser.add_argument(
        "--no-rules",
        action="store_true",
        help=argparse.SUPPRESS,  # deprecated; scoring is always deterministic
    )
    parser.add_argument(
        "--semantic",
        action="store_true",
        help=(
            "Catch skill synonyms string matching misses, via embeddings. "
            "Needs GOOGLE_API_KEY. Can only raise a score, never lower it."
        ),
    )
    parser.add_argument(
        "--ocr",
        action="store_true",
        help=(
            "Recover scanned PDFs that have no text layer. Runs only on files "
            "that would otherwise fail, so normal PDFs are unaffected."
        ),
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON, not a table")
    parser.add_argument("--log-level", default=None, help="DEBUG/INFO/WARNING/ERROR")
    return parser


def _build_embedder(requested: bool, settings) -> object | None:
    """Construct an embedder, or return None to fall back to string matching.

    Degrades rather than fails: asking for semantic matching without a key
    prints one warning and continues on string matching, because losing a whole
    screening over an optional enhancement would be the wrong trade.
    """
    if not (requested or settings.semantic_matching):
        return None
    if not settings.has_google_key:
        print(
            "warning: --semantic needs GOOGLE_API_KEY (Groq has no embeddings "
            "API). Continuing with string matching only.",
            file=sys.stderr,
        )
        return None

    from recruiter.adapters.embeddings import (
        CachingEmbeddingProvider,
        GeminiEmbeddingProvider,
    )

    # Wrapped in the cache so the job's requirements and the null baseline are
    # embedded once for the whole batch, not once per resume.
    return CachingEmbeddingProvider(GeminiEmbeddingProvider(settings=settings))


def _build_registry(requested: bool, settings):
    """Build the reader set, with an OCR fallback when asked for."""
    from recruiter.adapters.readers import build_registry

    if not (requested or settings.ocr_enabled):
        return build_registry()

    from recruiter.adapters.ocr import RapidOcrEngine

    return build_registry(ocr=RapidOcrEngine(scale=settings.ocr_scale))


#: Compact labels for the per-component breakdown.
_COMPONENT_LABELS = {
    "required_skills": "req",
    "preferred_skills": "pref",
    "experience": "exp",
    "education": "edu",
}


def _print_candidate(rank: int, candidate) -> None:
    match = candidate.match
    breakdown = ""
    if match.components:
        parts = [
            f"{_COMPONENT_LABELS.get(name, name)} {ratio:.0%}"
            for name, ratio in match.components.items()
        ]
        breakdown = "   [" + " | ".join(parts) + "]"
    print(f"  {rank}. {candidate.name:<28} {match.score:6.2f}%{breakdown}")
    if match.verdict:
        print(f"       verdict : {match.verdict}")
    if match.missing_skills:
        print(f"       missing : {', '.join(match.missing_skills[:6])}")


def render(report: ScreeningReport, *, top: int, bottom: int) -> None:
    """Print the report. Called once, after the batch - never inside the loop."""
    print()
    print("=" * 72)
    print(f"  SCREENING REPORT - {report.job_role}")
    print("=" * 72)
    print(
        f"  scored {len(report.results)} | failed {len(report.failures)} "
        f"| {report.total_tokens:,} tokens"
    )

    if report.results:
        print(f"\n  TOP {min(top, len(report.results))} CANDIDATES")
        print("  " + "-" * 68)
        for rank, candidate in enumerate(report.top(top), start=1):
            _print_candidate(rank, candidate)

        # Only meaningful when the two lists are actually different people.
        if len(report.results) > top:
            print(f"\n  LOWEST {min(bottom, len(report.results))} CANDIDATES")
            print("  " + "-" * 68)
            for rank, candidate in enumerate(report.bottom(bottom), start=1):
                _print_candidate(rank, candidate)

    if report.failures:
        print("\n  FAILED")
        print("  " + "-" * 68)
        for failure in report.failures:
            print(f"  ! {failure.filename}  [{failure.stage}] {failure.error}")
    print()


def report_to_dict(report: ScreeningReport) -> dict:
    return {
        "job_role": report.job_role,
        "total_tokens": report.total_tokens,
        "results": [
            {
                "filename": c.filename,
                "name": c.name,
                "score": c.match.score,
                "llm_score": c.match.llm_score,
                "rule_score": c.match.rule_score,
                "components": c.match.components,
                "experience_met": c.match.experience_met,
                "matching_skills": c.match.matching_skills,
                "missing_skills": c.match.missing_skills,
                "verdict": c.match.verdict,
                "details": c.match.details,
            }
            for c in report.ranked()
        ],
        "failures": [
            {"filename": f.filename, "stage": f.stage, "error": f.error}
            for f in report.failures
        ],
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    setup_logging(args.log_level or settings.log_level)

    try:
        if not args.jd.is_file():
            raise RecruiterError(f"Job description file not found: {args.jd}")
        job_text = args.jd.read_text(encoding="utf-8")

        folder = args.resumes or settings.resume_dir
        resume_paths = discover_resumes(folder)
        if not resume_paths:
            raise RecruiterError(f"No .pdf/.docx resumes found in {folder}")

        provider = GroqProvider(settings=settings)
        embedder = _build_embedder(args.semantic, settings)
        registry = _build_registry(args.ocr, settings)

        if args.no_rules:
            print(
                "note: --no-rules no longer does anything. Scoring is always "
                "deterministic; the model only writes the explanation.",
                file=sys.stderr,
            )

        job, _ = parse_job_description(job_text, provider)
        report = screen_resumes(
            job,
            resume_paths,
            provider,
            embedder=embedder,
            registry=registry,
            explain=not args.no_explain,
        )

        if args.json:
            print(json.dumps(report_to_dict(report), indent=2))
        else:
            render(report, top=args.top, bottom=args.bottom)

        # Non-zero exit if nothing at all could be scored - CI and cron need it.
        return 0 if report.results else 1

    except RecruiterError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
