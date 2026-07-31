"""Pure similarity maths. No network, no provider."""

import pytest

from recruiter.domain.similarity import (
    NULL_BASELINE_SKILLS,
    SEMANTIC_Z_THRESHOLD,
    cosine,
    null_statistics,
    z_score,
)


def test_identical_vectors_are_one():
    assert cosine([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_orthogonal_vectors_are_zero():
    assert cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_opposite_vectors_are_minus_one():
    assert cosine([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)


def test_magnitude_does_not_affect_cosine():
    assert cosine([1.0, 1.0], [5.0, 5.0]) == pytest.approx(1.0)


def test_zero_vector_is_neutral_not_a_match():
    """An undefined angle must not read as a perfect match."""
    assert cosine([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="length mismatch"):
        cosine([1.0, 2.0], [1.0])


def test_null_statistics_returns_mean_and_stdev():
    target = [1.0, 0.0]
    baseline = [[1.0, 0.0], [0.0, 1.0]]  # cosines: 1.0 and 0.0
    mean, stdev = null_statistics(target, baseline)
    assert mean == pytest.approx(0.5)
    assert stdev == pytest.approx(0.5)


def test_null_statistics_rejects_empty_baseline():
    with pytest.raises(ValueError, match="must not be empty"):
        null_statistics([1.0, 0.0], [])


def test_z_score_counts_standard_deviations():
    assert z_score(0.9, 0.5, 0.1) == pytest.approx(4.0)


def test_z_score_fails_closed_on_zero_stdev():
    """No spread to measure against must not read as an infinite match."""
    assert z_score(0.99, 0.5, 0.0) == 0.0


def test_baseline_skills_are_unrelated_and_plentiful():
    """Too few baseline items makes the stdev unstable."""
    assert len(NULL_BASELINE_SKILLS) >= 5
    assert len(set(NULL_BASELINE_SKILLS)) == len(NULL_BASELINE_SKILLS)


def test_threshold_is_conservative():
    """Calibrated: true matches scored >=8.1, false positives <=4.4."""
    assert 4.4 < SEMANTIC_Z_THRESHOLD < 8.1


def test_z_score_separates_on_real_calibration_numbers():
    """Regression for the finding that raw cosine cannot separate these.

    Figures are the ones actually measured against gemini-embedding-001 for the
    requirement "Data structure implementation":

        null baseline mean 0.657, stdev 0.020
        strong candidate best cosine 0.866 -> z = 10.4
        weak   candidate best cosine 0.669 -> z =  0.6

    In raw cosine terms those two candidates differ by 0.197 on a scale where
    unrelated text already sits at 0.657 - which is why the absolute number is
    not usable as a threshold but the z-score is.
    """
    mean, stdev = 0.657, 0.020

    strong = z_score(0.866, mean, stdev)
    weak = z_score(0.669, mean, stdev)

    assert strong == pytest.approx(10.45, abs=0.1)
    assert weak == pytest.approx(0.6, abs=0.1)
    assert strong > SEMANTIC_Z_THRESHOLD > weak
