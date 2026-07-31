"""Deterministic education matching, including the edge cases."""

import pytest

from recruiter.domain.education import (
    BACHELORS,
    DOCTORATE,
    MASTERS,
    UNKNOWN,
    degree_level,
    match_education,
)


@pytest.mark.parametrize(
    ("text", "level"),
    [
        ("PhD in Computer Science", DOCTORATE),
        ("Doctorate", DOCTORATE),
        ("M.Tech", MASTERS),
        ("Master of Science", MASTERS),
        ("MBA", MASTERS),
        ("MS in Statistics", MASTERS),
        ("B.Tech in CSE", BACHELORS),
        ("Bachelor of Engineering", BACHELORS),
        ("BCA", BACHELORS),
        ("B.E.", BACHELORS),
        ("B.E in Mechanical", BACHELORS),
        ("M.E.", MASTERS),
        ("M.S. in Computer Science", MASTERS),
    ],
)
def test_degree_level_recognises_common_forms(text, level):
    assert degree_level(text) == level


@pytest.mark.parametrize(
    "text",
    ["Systems Engineer", "Business Analyst", "Massachusetts", "nothing here"],
)
def test_degree_level_does_not_false_positive(text):
    """'ms' inside 'systems', 'ba' inside nothing, etc."""
    assert degree_level(text) == UNKNOWN


def test_punctuation_and_spacing_variants_are_equivalent():
    assert degree_level("B.Tech") == degree_level("B Tech") == degree_level("BTech")


def test_highest_level_in_a_string_wins():
    assert degree_level("Bachelor's or Master's degree") == MASTERS


# --- match_education ------------------------------------------------------


def test_exact_level_matches():
    result = match_education(["Bachelor's degree"], ["B.Tech"])
    assert result.met is True
    assert result.ratio == 1.0


def test_higher_degree_satisfies_lower_requirement():
    """The case naive string matching gets backwards."""
    result = match_education(["Bachelor's degree"], ["M.Tech in Computer Science"])
    assert result.met is True
    assert result.ratio == 1.0


def test_one_level_short_gets_partial_credit():
    result = match_education(["PhD"], ["M.Tech"])
    assert result.met is False
    assert 0.0 < result.ratio < 1.0


def test_two_levels_short_gets_less_credit():
    one = match_education(["PhD"], ["M.Tech"]).ratio
    two = match_education(["PhD"], ["B.Tech"]).ratio
    assert two < one


def test_no_requirement_is_neutral_not_zero():
    """A vague JD must not penalise the candidate."""
    result = match_education(["experience preferred"], ["B.Tech"])
    assert result.ratio == 1.0
    assert result.met is None


def test_unknown_candidate_education_is_flagged_for_review():
    result = match_education(["Bachelor's degree"], ["Self-taught developer"])
    assert result.met is None
    assert result.ratio == 0.5
    assert "review" in result.detail


def test_empty_candidate_education_is_flagged_not_failed():
    result = match_education(["Bachelor's degree"], [])
    assert result.met is None
    assert result.ratio == 0.5


def test_multiple_requirements_take_the_highest_bar():
    """A JD listing several acceptable degrees is satisfied at the top of them."""
    result = match_education(
        ["Bachelor's degree", "Master's preferred"], ["B.Tech"]
    )
    # Highest required is Master's; a Bachelor's is one short.
    assert result.met is False
