"""Deterministic ATS resume scoring.

This scores a resume *on its own terms* - how well-built and machine-parseable
it is - independently of any job description. That is a different question from
`domain.scoring`, which measures fit against a specific role.

Two principles, both inherited from the rest of this codebase and both load-
bearing here:

  1. No LLM does any scoring. Every number is arithmetic over the text, so the
     same resume always earns the same score and every deduction can be pointed
     at a concrete rule. Real applicant-tracking systems are rule-based text
     parsers, not language models; scoring one with an LLM would be neither
     reproducible nor explainable, and "explain every deduction" would be a
     promise the code could not keep.

  2. It runs on raw text alone. Formatting, grammar and readability are
     properties of the bytes, not of a parsed object, so this needs no network
     and no API quota. A parsed `Resume` can be passed to sharpen the skills and
     projects signals, but it is strictly optional enrichment.

Every deduction carries both a `reason` (what cost points, for the candidate)
and a `suggestion` (what to do about it). The report aggregates the suggestions,
highest-impact first, which is the "generate improvement suggestions" deliverable
falling out of the scoring rather than being a separate guessing step.
"""

import re

from recruiter.domain.education import degree_level
from recruiter.domain.models import Resume

__all__ = [
    "ATSReport",
    "Deduction",
    "DimensionScore",
    "looks_fragmented",
    "score_ats",
]

# --- dimension weights ----------------------------------------------------
# Sum to 1.0 (asserted in tests). Content dimensions - what the resume actually
# says - are weighted above presentation, because a beautifully formatted resume
# with no quantified impact is the weaker document.
WEIGHT_FORMATTING = 0.15
WEIGHT_KEYWORDS = 0.15
WEIGHT_EXPERIENCE = 0.15
WEIGHT_ACHIEVEMENTS = 0.15
WEIGHT_PROJECTS = 0.10
WEIGHT_EDUCATION = 0.10
WEIGHT_GRAMMAR = 0.10
WEIGHT_READABILITY = 0.10


# --- result types ---------------------------------------------------------


class Deduction:
    """One rule that cost points, with the reason and the fix.

    `points` is a positive magnitude subtracted from a dimension's 100.
    """

    __slots__ = ("points", "reason", "suggestion")

    def __init__(self, points: float, reason: str, suggestion: str) -> None:
        self.points = points
        self.reason = reason
        self.suggestion = suggestion

    def __repr__(self) -> str:
        return f"Deduction(-{self.points:g}, {self.reason!r})"


class DimensionScore:
    """Score for one ATS dimension, plus the deductions that produced it."""

    __slots__ = ("name", "weight", "deductions")

    def __init__(self, name: str, weight: float, deductions: list[Deduction]) -> None:
        self.name = name
        self.weight = weight
        self.deductions = deductions

    @property
    def score(self) -> float:
        """100 minus every deduction, floored at 0."""
        return round(max(0.0, 100.0 - sum(d.points for d in self.deductions)), 1)

    def __repr__(self) -> str:
        return f"DimensionScore({self.name}={self.score})"


class ATSReport:
    """The full deterministic ATS assessment of one resume."""

    __slots__ = ("dimensions", "warnings")

    def __init__(
        self, dimensions: list[DimensionScore], warnings: list[str] | None = None
    ) -> None:
        self.dimensions = dimensions
        #: Reasons the score itself should be distrusted (e.g. garbled input),
        #: as opposed to deductions, which are things wrong with the resume.
        self.warnings = warnings or []

    @property
    def overall(self) -> float:
        """Weighted mean of the dimension scores, 0-100."""
        total_weight = sum(d.weight for d in self.dimensions)
        if not total_weight:
            return 0.0
        weighted = sum(d.score * d.weight for d in self.dimensions)
        return round(weighted / total_weight, 1)

    @property
    def grade(self) -> str:
        """Letter band, for a quick human read of the number."""
        score = self.overall
        for threshold, letter in ((90, "A"), (80, "B"), (70, "C"), (55, "D")):
            if score >= threshold:
                return letter
        return "F"

    def suggestions(self) -> list[str]:
        """Every deduction's fix, de-duplicated, highest-impact first."""
        ranked = sorted(
            (d for dim in self.dimensions for d in dim.deductions),
            key=lambda d: d.points,
            reverse=True,
        )
        seen: set[str] = set()
        out: list[str] = []
        for deduction in ranked:
            if deduction.suggestion not in seen:
                seen.add(deduction.suggestion)
                out.append(deduction.suggestion)
        return out

    def as_dict(self) -> dict:
        return {
            "overall": self.overall,
            "grade": self.grade,
            "warnings": self.warnings,
            "dimensions": [
                {
                    "name": dim.name,
                    "score": dim.score,
                    "weight": dim.weight,
                    "deductions": [
                        {"points": d.points, "reason": d.reason, "fix": d.suggestion}
                        for d in dim.deductions
                    ],
                }
                for dim in self.dimensions
            ],
            "suggestions": self.suggestions(),
        }


# --- text primitives ------------------------------------------------------

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
_WORD = re.compile(r"[A-Za-z][A-Za-z'+#.-]*")
_NUMBER = re.compile(r"\b\d[\d,.]*\b")
_PERCENT_OR_MONEY = re.compile(r"(\d+(\.\d+)?\s*%|[$₹€£]\s*\d)")
_BULLET = re.compile(r"(^|\n)\s*[-*•▪◦‣·]", re.MULTILINE)
_CAPS_WORD = re.compile(r"\b[A-Z]{5,}\b")

#: Section headers, by the dimension they satisfy. Matched case-insensitively as
#: whole words, so "work experience", "employment", "professional experience"
#: all count for experience.
_SECTIONS: dict[str, tuple[str, ...]] = {
    "experience": ("experience", "employment", "work history", "professional"),
    "education": ("education", "academic", "qualification"),
    "skills": ("skills", "technical skills", "technologies", "competencies"),
    "projects": ("projects", "personal projects", "academic projects"),
}

#: Strong resume verbs. Presence signals achievement-oriented writing; absence
#: signals passive "responsible for" phrasing that recruiters discount.
_ACTION_VERBS: frozenset[str] = frozenset(
    {
        "achieved", "built", "created", "designed", "developed", "delivered",
        "drove", "engineered", "implemented", "improved", "increased", "launched",
        "led", "managed", "optimised", "optimized", "reduced", "shipped",
        "spearheaded", "streamlined", "automated", "architected", "migrated",
        "scaled", "deployed", "mentored", "founded", "initiated", "resolved",
        "boosted", "cut", "won", "awarded", "published", "presented",
    }
)

#: Small hard-skill lexicon, used only when no parsed `Resume` is supplied, to
#: estimate keyword richness from raw text. Not exhaustive by design - the
#: parsed-Resume path is the accurate one; this is the offline fallback.
_SKILL_LEXICON: frozenset[str] = frozenset(
    {
        "python", "java", "javascript", "typescript", "c", "c++", "c#", "go",
        "rust", "kotlin", "swift", "ruby", "php", "scala", "r", "matlab",
        "react", "angular", "vue", "node", "django", "flask", "fastapi", "spring",
        "sql", "postgresql", "mysql", "mongodb", "redis", "kafka", "rabbitmq",
        "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "jenkins",
        "git", "linux", "html", "css", "tailwind", "graphql", "rest",
        "pytorch", "tensorflow", "pandas", "numpy", "spark", "airflow", "snowflake",
        "excel", "tableau", "powerbi", "figma", "selenium", "playwright",
    }
)


def looks_fragmented(text: str) -> bool:
    """True when extraction produced character-spaced garbage.

    Some PDFs extract with a space between every glyph - "g i t h u b . c o m" -
    which turns every letter into its own token and makes every text metric
    meaningless (2000+ "words", hundreds of standalone "i"s). A high ratio of
    single-character alphabetic tokens is the unmistakable fingerprint.

    Detection, not repair: de-spacing heuristically would risk corrupting good
    text, so the honest move is to flag the score as unreliable and point at the
    real fix (OCR / a better extraction), which the pipeline already supports.
    """
    tokens = _WORD.findall(text)
    if len(tokens) < 20:
        return False
    single = sum(1 for token in tokens if len(token) == 1)
    return single / len(tokens) > 0.4


def _sentences(text: str) -> list[str]:
    """Split into sentence-like units.

    Resume bullets frequently have no terminal punctuation, so a newline ends a
    unit just as a period does - otherwise a whole bulleted section would read
    as one enormous sentence and wreck the readability maths.
    """
    parts = re.split(r"[.!?\n]+", text)
    return [p.strip() for p in parts if p.strip()]


def _count_syllables(word: str) -> int:
    """Heuristic syllable count for Flesch. Vowel-group counting.

    Deliberately approximate - a full pronunciation dictionary is overkill for a
    readability *band*. Documented as heuristic so no one mistakes it for exact.
    """
    word = word.lower()
    vowels = "aeiouy"
    count = 0
    prev_vowel = False
    for char in word:
        is_vowel = char in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if word.endswith("e") and count > 1:
        count -= 1
    return max(1, count)


# --- dimensions -----------------------------------------------------------
# Each returns a list of Deductions. A dimension with no deductions scores 100.


def _score_formatting(text: str) -> list[Deduction]:
    d: list[Deduction] = []
    lower = text.lower()

    if not _EMAIL.search(text):
        d.append(Deduction(20, "no email address found",
                           "Add a professional email address to the header."))
    if not _PHONE.search(text):
        d.append(Deduction(10, "no phone number found",
                           "Add a phone number so recruiters can reach you."))

    for section in ("experience", "education", "skills"):
        if not any(kw in lower for kw in _SECTIONS[section]):
            d.append(Deduction(
                12, f"no clear '{section}' section heading",
                f"Add a clearly labelled {section.title()} section - ATS parsers "
                "key off standard headings."))

    words = _WORD.findall(text)
    if len(words) < 150:
        d.append(Deduction(15, f"very short ({len(words)} words)",
                           "Expand to at least ~1 page; a thin resume reads as "
                           "inexperience."))
    elif len(words) > 1200:
        d.append(Deduction(10, f"very long ({len(words)} words)",
                           "Trim toward 1-2 pages; ATS and recruiters skim."))

    if len(words) > 250 and not _BULLET.search(text):
        d.append(Deduction(12, "no bullet points detected - dense paragraphs",
                           "Break responsibilities into bullet points; walls of "
                           "text parse and scan poorly."))
    return d


def _score_keywords(text: str, resume: Resume | None) -> list[Deduction]:
    d: list[Deduction] = []
    lower = text.lower()

    if resume is not None and resume.skills:
        skill_count = len({s.strip().lower() for s in resume.skills if s.strip()})
        source = "listed"
    else:
        skill_count = sum(1 for skill in _SKILL_LEXICON if skill in lower)
        source = "detected"

    if skill_count < 3:
        d.append(Deduction(30, f"only {skill_count} skills {source}",
                           "List your core hard skills explicitly; ATS keyword "
                           "matching depends on them."))
    elif skill_count < 6:
        d.append(Deduction(15, f"only {skill_count} skills {source}",
                           "Add more relevant hard skills - aim for 8+ concrete "
                           "technologies or tools."))

    verbs = {w.lower() for w in _WORD.findall(text)} & _ACTION_VERBS
    if len(verbs) < 3:
        d.append(Deduction(20, f"few strong action verbs ({len(verbs)})",
                           "Start bullets with strong verbs (built, led, "
                           "improved) instead of 'responsible for'."))
    elif len(verbs) < 6:
        d.append(Deduction(8, f"limited variety of action verbs ({len(verbs)})",
                           "Vary your action verbs across bullets."))
    return d


def _score_projects(text: str, resume: Resume | None) -> list[Deduction]:
    lower = text.lower()
    if resume is not None:
        count = len(resume.projects)
    else:
        count = sum(1 for kw in _SECTIONS["projects"] if kw in lower)
    if count == 0:
        return [Deduction(60, "no projects section found",
                          "Add a Projects section - concrete projects are the "
                          "strongest signal for early-career candidates.")]
    if count == 1:
        return [Deduction(20, "only one project listed",
                          "Add a second project to show breadth.")]
    return []


def _score_experience(text: str, resume: Resume | None) -> list[Deduction]:
    d: list[Deduction] = []
    lower = text.lower()

    has_section = any(kw in lower for kw in _SECTIONS["experience"])
    has_roles = resume is not None and bool(resume.experiences)
    if not has_section and not has_roles:
        d.append(Deduction(40, "no work experience section found",
                           "Add an Experience section with roles, dates and "
                           "outcomes (internships count)."))

    if resume is not None and resume.total_experience_years is None and not has_roles:
        d.append(Deduction(15, "no datable work experience",
                           "Include start/end dates so duration is unambiguous."))

    # Quantified experience: numbers appearing near experience content.
    if not _NUMBER.search(text):
        d.append(Deduction(15, "no numbers anywhere - nothing quantified",
                           "Quantify impact (team size, %, latency, revenue)."))
    return d


def _score_education(text: str, resume: Resume | None) -> list[Deduction]:
    if resume is not None and resume.education:
        level = max((degree_level(item) for item in resume.education), default=0)
    else:
        level = degree_level(text)
    if level == 0:
        return [Deduction(50, "no recognisable degree or education section",
                          "Add an Education section naming your degree and "
                          "institution.")]
    return []


def _score_achievements(text: str) -> list[Deduction]:
    d: list[Deduction] = []
    metrics = len(_PERCENT_OR_MONEY.findall(text))
    numbers = len(_NUMBER.findall(text))

    if metrics == 0 and numbers < 2:
        d.append(Deduction(45, "no quantified achievements",
                           "Add measurable outcomes: '%', counts, money, time "
                           "saved. Numbers are what recruiters remember."))
    elif metrics == 0:
        d.append(Deduction(20, "numbers present but no %/currency metrics",
                           "Frame achievements with concrete metrics (%, ₹/$, "
                           "users, latency)."))

    verbs = {w.lower() for w in _WORD.findall(text)} & _ACTION_VERBS
    if len(verbs) < 3:
        d.append(Deduction(15, "achievements not framed as accomplishments",
                           "Lead with outcome verbs (improved, reduced, "
                           "delivered) rather than duties."))
    return d


def _score_grammar(text: str) -> list[Deduction]:
    """Heuristic style/convention checks - NOT a full grammar engine.

    A real grammar checker needs a heavy dependency (LanguageTool + a JRE) that
    is not available here. These are the conventions ATS-oriented resume advice
    actually enforces, and they are deterministic. Named honestly so no one
    mistakes this for spell/grammar checking.
    """
    d: list[Deduction] = []

    # Penalty-only dimension guard: with almost no text there are no mistakes to
    # find, which would otherwise read as a perfect grammar score on an empty
    # resume. Absence of content is not clean writing. Real resumes clear this
    # by an order of magnitude (formatting already flags anything < 150 words).
    if len(_WORD.findall(text)) < 25:
        return [Deduction(30, "too little text to assess writing quality",
                          "Add substantive content before grammar can be judged.")]

    first_person = len(re.findall(r"\b(i|me|my|myself)\b", text, re.IGNORECASE))
    if first_person >= 5:
        d.append(Deduction(15, f"first-person pronouns used {first_person} times",
                           "Drop 'I/my' - resume convention is implied first "
                           "person ('Built X', not 'I built X')."))
    elif first_person >= 2:
        d.append(Deduction(6, f"first-person pronouns used {first_person} times",
                           "Remove 'I/my' from bullets."))

    shouting = _CAPS_WORD.findall(text)
    if len(shouting) >= 5:
        d.append(Deduction(10, f"{len(shouting)} all-caps words - reads as "
                           "shouting", "Use normal case; reserve capitals for "
                           "acronyms."))

    doubles = re.findall(r"\b(\w+)\s+\1\b", text, re.IGNORECASE)
    if doubles:
        d.append(Deduction(8, f"repeated words ({', '.join(doubles[:3])})",
                           "Proofread for duplicated words."))
    return d


def _score_readability(text: str) -> list[Deduction]:
    d: list[Deduction] = []
    sentences = _sentences(text)
    words = _WORD.findall(text)
    if not sentences or not words:
        return [Deduction(50, "too little text to assess readability",
                          "Add substantive content.")]

    avg_len = len(words) / len(sentences)
    if avg_len > 32:
        d.append(Deduction(20, f"very long lines (avg {avg_len:.0f} words)",
                           "Shorten bullets to one idea each, ~15-20 words."))
    elif avg_len > 24:
        d.append(Deduction(8, f"long lines (avg {avg_len:.0f} words)",
                           "Tighten longer bullets."))

    syllables = sum(_count_syllables(w) for w in words)
    flesch = (
        206.835 - 1.015 * (len(words) / len(sentences))
        - 84.6 * (syllables / len(words))
    )
    if flesch < 15:
        d.append(Deduction(15, f"very dense wording (Flesch {flesch:.0f})",
                           "Simplify phrasing; dense jargon slows every reader."))
    return d


# --- entry point ----------------------------------------------------------


def score_ats(text: str, resume: Resume | None = None) -> ATSReport:
    """Score a resume's ATS-friendliness from its raw text.

    Args:
        text: the resume's extracted plain text.
        resume: optional parsed `Resume`. When given, skills / projects /
            experience / education signals come from the structured object
            instead of being re-derived from text - more accurate, but never
            required. `text` alone is enough.

    Deterministic: identical inputs always yield an identical report.
    """
    dimensions = [
        DimensionScore("formatting", WEIGHT_FORMATTING, _score_formatting(text)),
        DimensionScore("keywords", WEIGHT_KEYWORDS, _score_keywords(text, resume)),
        DimensionScore("experience", WEIGHT_EXPERIENCE, _score_experience(text, resume)),
        DimensionScore("achievements", WEIGHT_ACHIEVEMENTS, _score_achievements(text)),
        DimensionScore("projects", WEIGHT_PROJECTS, _score_projects(text, resume)),
        DimensionScore("education", WEIGHT_EDUCATION, _score_education(text, resume)),
        DimensionScore("grammar", WEIGHT_GRAMMAR, _score_grammar(text)),
        DimensionScore("readability", WEIGHT_READABILITY, _score_readability(text)),
    ]

    warnings: list[str] = []
    if looks_fragmented(text):
        warnings.append(
            "text extraction looks garbled (a space between every character) - "
            "the PDF likely needs OCR; the scores below are unreliable"
        )
    return ATSReport(dimensions, warnings)
