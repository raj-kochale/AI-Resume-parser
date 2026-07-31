"""Semantic rescue service and embedding cache. No network."""

import pytest

from recruiter.adapters.embeddings.cache import CachingEmbeddingProvider
from recruiter.domain.errors import EmbeddingError
from recruiter.domain.models import JobDescription, Resume
from recruiter.domain.scoring import rule_score
from recruiter.prompts.schema_hint import compact_schema  # noqa: F401  (import smoke)
from recruiter.services.semantic_skills import rescue_missing_skills


class FakeEmbedder:
    """Maps known phrases onto hand-placed vectors in a tiny space.

    Deterministic and offline. Axis 0 is "frontend", axis 1 is "containers",
    axis 2 is "unrelated" - so related concepts point the same way regardless of
    sharing any characters, which is exactly the property under test.

    Unknown text (the null baseline) gets a *varied* vector in the unrelated
    direction rather than one fixed vector. That matters: an identical vector
    for every baseline item gives the null distribution zero standard deviation,
    which `z_score` deliberately fails closed on, so a constant fake would make
    every rescue impossible for the wrong reason.
    """

    name = "fake"
    dimensions = 3

    _VECTORS = {
        "React": [1.0, 0.0, 0.0],
        "component-based frontend UI work": [0.98, 0.0, 0.02],
        "Kubernetes": [0.0, 1.0, 0.0],
        "container orchestration": [0.0, 0.97, 0.03],
        "Underwater basket weaving": [0.02, 0.03, 0.99],
    }

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.kinds: list[str] = []

    @staticmethod
    def _unrelated(text: str) -> list[float]:
        # Stable across processes - builtins.hash is salted per-run.
        seed = sum(ord(char) for char in text)
        return [0.02 + (seed % 7) / 100, 0.02 + (seed % 5) / 100, 0.99]

    def embed(self, texts: list[str], *, kind: str = "document") -> list[list[float]]:
        self.calls.append(list(texts))
        self.kinds.append(kind)
        out = []
        for text in texts:
            # Strip the "skill: " frame the service applies.
            key = text.removeprefix("skill: ")
            out.append(self._VECTORS.get(key) or self._unrelated(key))
        return out


class ExplodingEmbedder:
    name = "boom"
    dimensions = 3

    def embed(self, texts: list[str], *, kind: str = "document") -> list[list[float]]:
        raise EmbeddingError("provider is down")


def test_rescues_a_true_synonym():
    rescued = rescue_missing_skills(
        ["React"], ["component-based frontend UI work"], FakeEmbedder()
    )
    assert rescued == frozenset({"React"})


def test_does_not_rescue_an_unrelated_skill():
    rescued = rescue_missing_skills(
        ["Kubernetes"], ["Underwater basket weaving"], FakeEmbedder()
    )
    assert rescued == frozenset()


def test_rescues_only_the_matching_requirement():
    rescued = rescue_missing_skills(
        ["React", "Kubernetes"], ["container orchestration"], FakeEmbedder()
    )
    assert rescued == frozenset({"Kubernetes"})


def test_empty_inputs_short_circuit_without_calling_provider():
    embedder = FakeEmbedder()
    assert rescue_missing_skills([], ["Python"], embedder) == frozenset()
    assert rescue_missing_skills(["Python"], [], embedder) == frozenset()
    assert embedder.calls == [], "should not pay for an embedding call"


def test_provider_failure_degrades_instead_of_raising():
    """An optional enhancement must never take a candidate down with it."""
    rescued = rescue_missing_skills(["React"], ["Vue"], ExplodingEmbedder())
    assert rescued == frozenset()


def test_threshold_is_respected():
    """An absurd threshold must rescue nothing, proving it is actually applied."""
    rescued = rescue_missing_skills(
        ["React"], ["component-based frontend UI work"], FakeEmbedder(), threshold=999.0
    )
    assert rescued == frozenset()


# --- interaction with scoring -------------------------------------------


@pytest.fixture
def semantic_job() -> JobDescription:
    return JobDescription(
        role="Frontend Engineer",
        required_skills=["React", "Kubernetes"],
        preferred_skills=[],
        minimum_experience=None,
        education_requirements=[],
        responsibilities=["build"],
    )


def test_semantic_matches_raise_the_score(semantic_job):
    resume = Resume(skills=["component-based frontend UI work"])
    before = rule_score(semantic_job, resume)
    after = rule_score(semantic_job, resume, semantic_matches=frozenset({"React"}))
    assert after.score > before.score
    assert "React" in after.required_matched


def test_semantic_matching_is_monotonic(semantic_job):
    """The core safety property: rescuing can never lower a score."""
    resume = Resume(skills=["React", "Kubernetes"])
    baseline = rule_score(semantic_job, resume)
    for extra in [frozenset(), frozenset({"React"}), frozenset({"React", "Kubernetes"})]:
        assert rule_score(semantic_job, resume, semantic_matches=extra).score >= (
            baseline.score
        )


def test_default_is_byte_identical_to_no_semantics(semantic_job):
    """Regression: existing callers must see exactly the previous behaviour."""
    resume = Resume(skills=["React"])
    default = rule_score(semantic_job, resume)
    explicit_none = rule_score(semantic_job, resume, semantic_matches=None)
    empty = rule_score(semantic_job, resume, semantic_matches=frozenset())
    assert default.score == explicit_none.score == empty.score
    assert default.required_missing == explicit_none.required_missing == empty.required_missing


# --- cache ---------------------------------------------------------------


def test_cache_avoids_re_embedding_known_text():
    inner = FakeEmbedder()
    cached = CachingEmbeddingProvider(inner)
    cached.embed(["skill: React", "skill: Kubernetes"])
    cached.embed(["skill: React", "skill: Kubernetes"])
    assert len(inner.calls) == 1, "second call should be served from cache"
    assert cached.stats()["hits"] == 2


def test_cache_deduplicates_within_one_call():
    inner = FakeEmbedder()
    cached = CachingEmbeddingProvider(inner)
    cached.embed(["skill: React", "skill: React", "skill: React"])
    assert inner.calls[0] == ["skill: React"]


def test_cache_preserves_input_order_and_length():
    cached = CachingEmbeddingProvider(FakeEmbedder())
    texts = ["skill: Kubernetes", "skill: React", "skill: Kubernetes"]
    out = cached.embed(texts)
    assert len(out) == 3
    assert out[0] == out[2]
    assert out[0] != out[1]


def test_cache_name_records_the_wrapped_provider():
    """Vectors from different models are not comparable; the name must say so."""
    assert CachingEmbeddingProvider(FakeEmbedder()).name == "cached:fake"


def test_cache_does_not_serve_a_query_vector_for_a_document():
    """Same text, different kind, different vector - the key must separate them."""
    inner = FakeEmbedder()
    cached = CachingEmbeddingProvider(inner)
    cached.embed(["skill: React"], kind="query")
    cached.embed(["skill: React"], kind="document")
    assert inner.kinds == ["query", "document"], "second call must not hit the cache"


# --- asymmetry ------------------------------------------------------------


def test_requirements_are_queries_and_skills_are_documents():
    """Regression for a measured failure.

    Embedding both sides identically scored a genuine synonym pair *below* an
    unrelated pair (margin -0.67). This asymmetry is what makes the signal work,
    and nothing else in the test suite would catch it being lost.
    """
    embedder = FakeEmbedder()
    rescue_missing_skills(["React"], ["component-based frontend UI work"], embedder)
    assert embedder.kinds[0] == "query", "requirements must be embedded as queries"
    assert embedder.kinds[1] == "document", "skills must be embedded as documents"
    assert embedder.kinds[2] == "document", "null baseline stands in for skills"
