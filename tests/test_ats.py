"""ATS scoring tests. Pure and offline - no network, no LLM, no quota.

The scorer is the deliverable's trust boundary: if it scored inconsistently or
its deductions did not match its numbers, "verify scores / debug inconsistencies"
would be unmeetable. So it gets dense coverage, including the determinism and
clamping properties.
"""

import pytest

from recruiter.domain.ats import (
    WEIGHT_ACHIEVEMENTS,
    WEIGHT_EDUCATION,
    WEIGHT_EXPERIENCE,
    WEIGHT_FORMATTING,
    WEIGHT_GRAMMAR,
    WEIGHT_KEYWORDS,
    WEIGHT_PROJECTS,
    WEIGHT_READABILITY,
    ATSReport,
    Deduction,
    DimensionScore,
    looks_fragmented,
    score_ats,
)
from recruiter.domain.models import Experience, Resume

# A deliberately strong resume: contact info, all sections, bullets, action
# verbs, quantified impact, a degree, many skills, short lines, no "I".
STRONG_RESUME = """\
ASHA RAO
asha.rao@example.com | +91 98765 43210 | Bengaluru

EDUCATION
B.Tech in Computer Science, IIT Delhi, 2021. GPA 8.9/10.

EXPERIENCE
Backend Engineer, CloudScale Systems (2021-2024)
- Built payment services in Python and Go handling 2M requests per day.
- Reduced p99 latency by 40% through query optimisation in PostgreSQL.
- Led a team of 4 engineers and mentored 2 interns.
- Cut infrastructure cost by 25% by migrating to Kubernetes.

SKILLS
Python, Go, PostgreSQL, Kafka, Docker, Kubernetes, AWS, Redis, gRPC

PROJECTS
- Designed an open-source rate limiter adopted by 300 developers.
- Developed a distributed cache reducing database load by 60%.
"""

# A deliberately weak resume: no contact, no sections, no numbers, first-person,
# shouting, one dense run-on line, no projects, no degree.
WEAK_RESUME = (
    "I am a hard worker and I am RESPONSIBLE FOR many many things and I "
    "believe I can do anything and I really really want this job because I "
    "think I am a good fit and I am passionate and I am dedicated and driven "
    "and I would love to contribute to your esteemed organisation in any way."
)


# --- weights & structure --------------------------------------------------


def test_weights_sum_to_one():
    """A drift here silently rescales every ATS score."""
    total = (
        WEIGHT_FORMATTING + WEIGHT_KEYWORDS + WEIGHT_EXPERIENCE
        + WEIGHT_ACHIEVEMENTS + WEIGHT_PROJECTS + WEIGHT_EDUCATION
        + WEIGHT_GRAMMAR + WEIGHT_READABILITY
    )
    assert total == pytest.approx(1.0)


def test_report_has_all_eight_dimensions():
    report = score_ats(STRONG_RESUME)
    names = {d.name for d in report.dimensions}
    assert names == {
        "formatting", "keywords", "experience", "achievements",
        "projects", "education", "grammar", "readability",
    }


# --- overall behaviour ----------------------------------------------------


def test_strong_resume_scores_well():
    report = score_ats(STRONG_RESUME)
    assert report.overall >= 80.0, report.as_dict()
    assert report.grade in {"A", "B"}


def test_weak_resume_scores_poorly():
    report = score_ats(WEAK_RESUME)
    # Grade F is the verdict that matters; the exact number is a scale choice.
    # A resume with no contact, sections, skills, projects, degree or metrics
    # is a failing document even though its prose is grammatical.
    assert report.grade == "F", report.as_dict()
    assert report.overall < 55.0


def test_strong_beats_weak():
    assert score_ats(STRONG_RESUME).overall > score_ats(WEAK_RESUME).overall


def test_scoring_is_deterministic():
    scores = {score_ats(STRONG_RESUME).overall for _ in range(20)}
    assert len(scores) == 1


def test_empty_text_does_not_crash_and_scores_low():
    report = score_ats("")
    assert 0.0 <= report.overall <= 100.0
    assert report.grade == "F"
    # Nothing at all must score below a resume that at least has real prose.
    assert report.overall < score_ats(WEAK_RESUME).overall


# --- per-dimension deductions --------------------------------------------


def _dim(report: ATSReport, name: str) -> DimensionScore:
    return next(d for d in report.dimensions if d.name == name)


def test_missing_email_deducts_formatting():
    report = score_ats("Experience Education Skills\n- Built things in Python.")
    reasons = " ".join(d.reason for d in _dim(report, "formatting").deductions)
    assert "email" in reasons


def test_no_quantification_deducts_achievements():
    text = "Experience: responsible for tasks. Education: a degree. Skills: things."
    report = score_ats(text)
    assert _dim(report, "achievements").score < 100.0


def test_quantified_achievements_score_higher():
    plain = "Managed the backend team and handled the deployment pipeline."
    quantified = "Reduced latency by 40% and cut costs by 25% across 3 services."
    assert (
        _dim(score_ats(quantified), "achievements").score
        > _dim(score_ats(plain), "achievements").score
    )


def test_first_person_overuse_deducts_grammar():
    report = score_ats(WEAK_RESUME)
    reasons = " ".join(d.reason for d in _dim(report, "grammar").deductions)
    assert "first-person" in reasons


def test_all_caps_deducts_grammar():
    # Long enough to clear the "too little text" grammar gate, so the all-caps
    # rule is what is actually being exercised.
    shouting = (
        "BUILT DESIGNED MANAGED DELIVERED SHIPPED the entire backend platform "
        "over three years while also handling deployment and on call duties "
        "for the whole team across many services and regions every single day."
    )
    reasons = " ".join(d.reason for d in _dim(score_ats(shouting), "grammar").deductions)
    assert "all-caps" in reasons


def test_repeated_words_deducts_grammar():
    reasons = " ".join(
        d.reason for d in _dim(score_ats(WEAK_RESUME), "grammar").deductions
    )
    assert "repeated" in reasons


def test_no_projects_deducts_projects():
    report = score_ats("Experience Education Skills, built in Python, 5 years.")
    assert _dim(report, "projects").score < 50.0


def test_no_education_deducts_education():
    report = score_ats("Experience Skills Projects - built things in Python.")
    assert _dim(report, "education").score < 60.0


def test_degree_is_recognised():
    report = score_ats("Education: B.Tech in Computer Science. Built in Python.")
    assert _dim(report, "education").score == 100.0


# --- clamping -------------------------------------------------------------


def test_dimension_score_never_below_zero():
    huge = [Deduction(500, "r", "s")]
    assert DimensionScore("x", 0.1, huge).score == 0.0


def test_overall_stays_in_range_for_worst_case():
    report = score_ats("x")
    assert 0.0 <= report.overall <= 100.0


# --- resume enrichment path ----------------------------------------------


def test_parsed_resume_sharpens_keyword_signal():
    """Skills the text does not spell out are still credited when parsed."""
    text = "Experience Education Projects. Worked on backend systems."
    resume = Resume(
        skills=["Python", "Go", "Kafka", "PostgreSQL", "Docker", "AWS", "Redis"],
        projects=["rate limiter", "cache"],
        education=["B.Tech Computer Science"],
        experiences=[Experience(company="X", role="Engineer")],
    )
    with_resume = score_ats(text, resume)
    without = score_ats(text)
    assert _dim(with_resume, "keywords").score >= _dim(without, "keywords").score


def test_parsed_resume_projects_override_text_detection():
    text = "Experience Education Skills - built things, no project word here."
    resume = Resume(projects=["a", "b"])
    assert _dim(score_ats(text, resume), "projects").score == 100.0


def test_parsed_resume_with_no_projects_is_penalised():
    text = "Experience Education Skills Projects heading present here."
    resume = Resume(projects=[])
    # Structured object says zero projects; that authoritative signal wins.
    assert _dim(score_ats(text, resume), "projects").score < 50.0


# --- suggestions ----------------------------------------------------------


def test_suggestions_are_generated_for_a_weak_resume():
    assert len(score_ats(WEAK_RESUME).suggestions()) >= 3


def test_suggestions_are_deduplicated():
    suggestions = score_ats(WEAK_RESUME).suggestions()
    assert len(suggestions) == len(set(suggestions))


def test_suggestions_are_ordered_by_impact():
    """Highest-point deduction's fix should surface first."""
    report = score_ats(WEAK_RESUME)
    all_deductions = sorted(
        (d for dim in report.dimensions for d in dim.deductions),
        key=lambda d: d.points,
        reverse=True,
    )
    assert report.suggestions()[0] == all_deductions[0].suggestion


def test_strong_resume_needs_few_suggestions():
    assert len(score_ats(STRONG_RESUME).suggestions()) <= 3


# --- explainability -------------------------------------------------------


def test_every_deduction_has_a_reason_and_a_fix():
    for report in (score_ats(STRONG_RESUME), score_ats(WEAK_RESUME), score_ats("x")):
        for dim in report.dimensions:
            for deduction in dim.deductions:
                assert deduction.reason.strip()
                assert deduction.suggestion.strip()
                assert deduction.points > 0


def test_dimension_score_equals_hundred_minus_deductions():
    """The number must be reconstructable from the listed deductions."""
    for dim in score_ats(WEAK_RESUME).dimensions:
        expected = max(0.0, 100.0 - sum(d.points for d in dim.deductions))
        assert dim.score == round(expected, 1)


def test_as_dict_is_serialisable_and_complete():
    import json

    payload = score_ats(STRONG_RESUME).as_dict()
    json.dumps(payload)  # must not raise
    assert set(payload) == {"overall", "grade", "warnings", "dimensions", "suggestions"}
    assert len(payload["dimensions"]) == 8


# --- garbled-extraction detection ----------------------------------------
# Regression for a real finding: one real resume PDF extracted as character-
# spaced text ("g i t h u b") and scored a confident-but-meaningless 60.5.


def test_character_spaced_text_is_detected_as_fragmented():
    garbled = "S u m m a r y  A  w e l l  o r g a n i z e d  c r e a t i v e"
    assert looks_fragmented(garbled)


def test_normal_text_is_not_fragmented():
    assert not looks_fragmented(STRONG_RESUME)
    assert not looks_fragmented(WEAK_RESUME)


def test_short_text_is_not_flagged_as_fragmented():
    """Too little text to judge - must not false-positive on a tiny snippet."""
    assert not looks_fragmented("a b c")


def test_fragmented_input_produces_a_warning():
    garbled = " ".join("a well organized creative goal oriented engineer built" * 6)
    garbled = " ".join(list("".join(garbled.split())))  # space every character
    report = score_ats(garbled)
    assert report.warnings
    assert "garbled" in report.warnings[0]


def test_clean_input_has_no_warnings():
    assert score_ats(STRONG_RESUME).warnings == []
