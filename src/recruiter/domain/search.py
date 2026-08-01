"""Pure helpers for semantic candidate search.

Two deterministic pieces sit under the embedding-based ranking:

  1. `candidate_document` - turns a parsed `Resume` into the text that gets
     embedded. Deliberately excludes name, email and phone: search ranks on
     capability, and feeding identity into the vector is both irrelevant and a
     bias risk (the same reason `services.matcher` scores blind to identity).

  2. `parse_query` - splits a recruiter's query into the part an embedding
     should handle (skills, role) and the part it should not (a years-of-
     experience number). "5 years" is arithmetic, not semantics; leaving it in
     the embedded text both weakens the semantic signal and can never enforce
     the constraint reliably. So it is pulled out here and applied as a
     deterministic factor during ranking.

No IO, no embeddings, no network - all of this is unit-testable offline.
"""

import re

from recruiter.domain.models import Resume

__all__ = [
    "QueryIntent",
    "candidate_document",
    "parse_query",
]


class QueryIntent:
    """A recruiter query split into its semantic and numeric parts."""

    __slots__ = ("raw", "semantic_text", "min_years")

    def __init__(self, raw: str, semantic_text: str, min_years: float | None) -> None:
        self.raw = raw
        #: The query with any experience clause removed - what gets embedded.
        self.semantic_text = semantic_text
        #: Minimum years of experience, if the query stated one, else None.
        self.min_years = min_years

    def __repr__(self) -> str:
        return (
            f"QueryIntent(semantic_text={self.semantic_text!r}, "
            f"min_years={self.min_years})"
        )


def candidate_document(resume: Resume) -> str:
    """Build the text to embed for one candidate.

    A focused profile embeds far better than raw resume text: the noise (dates,
    addresses, boilerplate) dilutes the vector. Identity fields are omitted on
    purpose - search is capability-first and must not rank on names.
    """
    parts: list[str] = []

    roles = [e.role for e in resume.experiences if e.role]
    if roles:
        parts.append("Roles: " + ", ".join(roles))

    if resume.skills:
        parts.append("Skills: " + ", ".join(resume.skills))

    if resume.total_experience_years is not None:
        years = resume.total_experience_years
        # Integer years read more naturally to the model ("5 years" not "5.0").
        rendered = int(years) if years == int(years) else years
        parts.append(f"Experience: {rendered} years")

    if resume.education:
        parts.append("Education: " + ", ".join(resume.education))

    if resume.projects:
        parts.append("Projects: " + ", ".join(resume.projects))

    return ". ".join(parts)


# A years-of-experience clause, with its optional lead-in ("with", "at least",
# "5+"). Captured as a whole so it can be stripped from the semantic text, with
# the number captured separately for the constraint.
_YEARS_CLAUSE = re.compile(
    r"\b(?:with|having|min(?:imum)?(?:\s+of)?|at\s+least|over|more\s+than)?\s*"
    r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)"
    r"(?:\s+(?:of\s+)?experience)?",
    re.IGNORECASE,
)

#: Connective debris left behind after cutting the clause out of the middle.
_DANGLING = re.compile(r"\s*(?:\bwith\b|\bhaving\b|,)\s*$", re.IGNORECASE)
_SPACE = re.compile(r"\s+")


def parse_query(query: str) -> QueryIntent:
    """Split a recruiter query into semantic text and a years constraint.

    Examples:
        "Python developer with Docker"    -> ("Python developer with Docker", None)
        "Cloud engineer with 5 years"     -> ("Cloud engineer", 5.0)
        "Data scientist, 3+ yrs in ML"    -> ("Data scientist, in ML", 3.0)

    Takes the first stated number as the lower bound, so "3 to 5 years" reads as
    3 - the minimum a recruiter will accept.
    """
    match = _YEARS_CLAUSE.search(query)
    min_years: float | None = None
    semantic = query

    if match:
        min_years = float(match.group(1))
        semantic = query[: match.start()] + " " + query[match.end() :]
        semantic = _SPACE.sub(" ", semantic).strip()
        semantic = _DANGLING.sub("", semantic).strip(" ,")

    # Never return empty semantic text - if the query was *only* an experience
    # clause, fall back to the raw query so there is still something to embed.
    if not semantic:
        semantic = query.strip()

    return QueryIntent(raw=query, semantic_text=semantic, min_years=min_years)
