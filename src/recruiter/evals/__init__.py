"""Evaluation harness for extraction quality.

Separate from `tests/` on purpose. Unit tests assert code behaviour and must be
deterministic and offline; these measure *model* behaviour, cost money, and
produce a score rather than a pass/fail. Mixing them would make the test suite
slow, flaky and expensive.
"""

from recruiter.evals.jd_cases import JD_CASES, JDExpectation
from recruiter.evals.jd_eval import FieldResult, JDEvalResult, evaluate_case

__all__ = [
    "JD_CASES",
    "FieldResult",
    "JDEvalResult",
    "JDExpectation",
    "evaluate_case",
]
