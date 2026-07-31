"""Measure job-description extraction accuracy across the labelled corpus.

    uv run python scripts/eval_jd_parser.py
    uv run python scripts/eval_jd_parser.py --case senior_backend.txt   # one file
    uv run python scripts/eval_jd_parser.py --verbose                   # dump parses

Exits non-zero when the weighted mean falls below the accuracy gate, so a prompt
change that quietly degrades extraction fails rather than merges.

Costs one LLM call per case.
"""

import argparse
import sys
from pathlib import Path

from recruiter.adapters.llm import GeminiProvider, GroqProvider, OpenRouterProvider
from recruiter.config import get_settings
from recruiter.domain.errors import RecruiterError
from recruiter.evals import JD_CASES, evaluate_case
from recruiter.observability import setup_logging
from recruiter.services.jd_parser import parse_job_description

JD_DIR = Path("data/jds")

#: The bar. Below this the parser is not fit to feed the scorer.
ACCURACY_GATE = 85.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", help="Run a single corpus file")
    parser.add_argument("--verbose", action="store_true", help="Print each parse")
    parser.add_argument("--log-level", default="WARNING")
    parser.add_argument(
        "--provider",
        choices=["groq", "gemini", "openrouter"],
        default="groq",
        help="Which LLM answers. Useful when one vendor's quota is exhausted.",
    )
    args = parser.parse_args(argv)

    setup_logging(args.log_level)
    settings = get_settings()
    providers = {
        "groq": GroqProvider,
        "gemini": GeminiProvider,
        "openrouter": OpenRouterProvider,
    }
    provider = providers[args.provider](settings=settings)

    cases = [c for c in JD_CASES if not args.case or c.filename == args.case]
    if not cases:
        print(f"no such case: {args.case}", file=sys.stderr)
        return 2

    results = []
    total_tokens = 0

    for expected in cases:
        path = JD_DIR / expected.filename
        if not path.is_file():
            print(f"missing corpus file: {path}", file=sys.stderr)
            return 2

        try:
            parsed, usage = parse_job_description(
                path.read_text(encoding="utf-8"), provider
            )
        except RecruiterError as exc:
            print(f"  {expected.filename:26s}  PARSE FAILED: {exc}", file=sys.stderr)
            return 2

        total_tokens += usage.total_tokens
        result = evaluate_case(parsed, expected)
        results.append(result)

        print(f"  {result.score:5.1f}%  {expected.filename}")
        for failure in result.failures:
            print(f"          FAIL {failure.name:18s} {failure.detail}")
        if args.verbose:
            print(f"          role      : {parsed.role}")
            print(f"          experience: {parsed.minimum_experience}")
            print(f"          required  : {parsed.required_skills}")
            print(f"          preferred : {parsed.preferred_skills}")
            print(f"          education : {parsed.education_requirements}")
            print(f"          responsib.: {len(parsed.responsibilities)} items")

    mean = round(sum(r.score for r in results) / len(results), 1)

    print()
    print("=" * 62)
    print(f"  cases {len(results)}   mean accuracy {mean}%   tokens {total_tokens:,}")

    # Which field is weakest across the corpus - that is what to fix next.
    tally: dict[str, int] = {}
    for result in results:
        for failure in result.failures:
            tally[failure.name] = tally.get(failure.name, 0) + 1
    if tally:
        print("  failures by field:")
        for name, count in sorted(tally.items(), key=lambda kv: -kv[1]):
            print(f"    {name:20s} {count}/{len(results)}")

    print(f"  gate {ACCURACY_GATE}%  ->  {'PASS' if mean >= ACCURACY_GATE else 'FAIL'}")
    print("=" * 62)
    return 0 if mean >= ACCURACY_GATE else 1


if __name__ == "__main__":
    raise SystemExit(main())
