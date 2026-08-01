"""Score real resumes for ATS-friendliness and print a per-deduction breakdown.

    uv run python scripts/score_ats.py                 # scores RECRUITER_RESUME_DIR
    uv run python scripts/score_ats.py --resumes path  # a specific folder
    uv run python scripts/score_ats.py --json

Fully offline: text is extracted with the local readers and scored by the pure
`domain.ats` module. No LLM, no API key, no quota - so this runs regardless of
provider limits.
"""

import argparse
import json
import sys
from pathlib import Path

from recruiter.adapters.readers import default_registry
from recruiter.config import get_settings
from recruiter.domain.ats import score_ats
from recruiter.domain.errors import RecruiterError
from recruiter.observability import setup_logging
from recruiter.services.pipeline import discover_resumes


def _bar(score: float, width: int = 20) -> str:
    # ASCII only - the Windows console codepage (cp1252) cannot encode block
    # glyphs, and a scoring tool should never crash on its own output.
    filled = round(score / 100 * width)
    return "#" * filled + "-" * (width - filled)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resumes", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--log-level", default="ERROR")
    args = parser.parse_args(argv)

    setup_logging(args.log_level)
    folder = args.resumes or get_settings().resume_dir

    try:
        paths = discover_resumes(folder)
    except RecruiterError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not paths:
        print(f"error: no .pdf/.docx resumes in {folder}", file=sys.stderr)
        return 2

    reports = []
    for path in paths:
        try:
            text = default_registry.read(path)
        except RecruiterError as exc:
            print(f"! {path.name}: {exc}", file=sys.stderr)
            continue
        reports.append((path.name, score_ats(text)))

    if args.json:
        print(json.dumps(
            {name: report.as_dict() for name, report in reports}, indent=2
        ))
        return 0

    for name, report in sorted(reports, key=lambda r: r[1].overall, reverse=True):
        print("=" * 70)
        print(f"  {report.overall:5.1f}  [{report.grade}]  {name}")
        print("=" * 70)
        for warning in report.warnings:
            print(f"    !! {warning}")
        for dim in sorted(report.dimensions, key=lambda d: d.score):
            print(f"    {dim.score:5.1f}  {_bar(dim.score)}  {dim.name}")
            for ded in dim.deductions:
                print(f"           -{ded.points:<4g} {ded.reason}")
        if report.suggestions():
            print("    top fixes:")
            for fix in report.suggestions()[:3]:
                print(f"      - {fix}")
        print()

    # Cross-resume consistency check: a run where every resume lands on the
    # exact same overall would signal the scorer is not discriminating.
    overalls = [r.overall for _, r in reports]
    if len(overalls) > 1 and len(set(overalls)) == 1:
        print("WARNING: every resume scored identically - scorer not "
              "discriminating.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
