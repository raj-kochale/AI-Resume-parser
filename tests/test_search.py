"""Semantic candidate search - offline. A fake embedder replaces the network.

The fake places each text on a fixed axis by topic, so "which candidate is
closest to this query" has a knowable right answer and ranking can be asserted
exactly, without a model.
"""

import pytest

from recruiter.domain.models import Experience, Resume
from recruiter.domain.search import candidate_document, parse_query
from recruiter.services.candidate_search import CandidateSearchIndex


class AxisEmbedder:
    """3-axis fake: [backend, cloud, frontend]. Topic decides direction.

    Deterministic and offline. A text's vector points along whichever topics its
    keywords mention, so cosine ranking mirrors topical relevance exactly.
    """

    name = "axis-fake"
    dimensions = 3

    _TOPICS = {
        0: ("python", "backend", "django", "api", "docker"),
        1: ("cloud", "aws", "kubernetes", "terraform", "devops"),
        2: ("react", "frontend", "css", "javascript", "ui"),
    }

    def embed(self, texts, *, kind="document"):
        out = []
        for text in texts:
            low = text.lower()
            vec = [0.0, 0.0, 0.0]
            for axis, words in self._TOPICS.items():
                vec[axis] = float(sum(w in low for w in words))
            if sum(vec) == 0.0:
                vec = [0.1, 0.1, 0.1]  # avoid a zero vector
            out.append(vec)
        return out


@pytest.fixture
def pool() -> dict[str, Resume]:
    return {
        "backend_sr": Resume(
            skills=["Python", "Django", "Docker", "API design"],
            total_experience_years=6.0,
            experiences=[Experience(role="Backend Engineer")],
        ),
        "backend_jr": Resume(
            skills=["Python", "Docker"],
            total_experience_years=1.0,
            experiences=[Experience(role="Junior Backend Developer")],
        ),
        "cloud_sr": Resume(
            skills=["AWS", "Kubernetes", "Terraform", "DevOps"],
            total_experience_years=7.0,
            experiences=[Experience(role="Cloud Engineer")],
        ),
        "frontend": Resume(
            skills=["React", "CSS", "JavaScript"],
            total_experience_years=4.0,
            experiences=[Experience(role="Frontend Developer")],
        ),
    }


@pytest.fixture
def index(pool) -> CandidateSearchIndex:
    idx = CandidateSearchIndex(AxisEmbedder())
    idx.build(pool)
    return idx


# --- query parsing (pure) -------------------------------------------------


def test_parse_query_without_years():
    intent = parse_query("Python developer with Docker")
    assert intent.min_years is None
    assert intent.semantic_text == "Python developer with Docker"


@pytest.mark.parametrize(
    ("query", "years", "semantic"),
    [
        ("Cloud engineer with 5 years", 5.0, "Cloud engineer"),
        ("Cloud engineer 5+ years", 5.0, "Cloud engineer"),
        ("Backend dev, at least 3 years experience", 3.0, "Backend dev"),
        ("Data scientist with 10 yrs", 10.0, "Data scientist"),
    ],
)
def test_parse_query_extracts_years_and_strips_clause(query, years, semantic):
    intent = parse_query(query)
    assert intent.min_years == years
    assert intent.semantic_text == semantic


def test_parse_query_of_only_years_keeps_something_to_embed():
    intent = parse_query("5 years")
    assert intent.min_years == 5.0
    assert intent.semantic_text  # never empty


# --- candidate document (pure) -------------------------------------------


def test_candidate_document_includes_capability_not_identity():
    doc = candidate_document(
        Resume(
            name="Jane Doe",
            email="jane@example.com",
            skills=["Python", "Docker"],
            total_experience_years=5.0,
            experiences=[Experience(role="Backend Engineer")],
            education=["B.Tech"],
        )
    )
    assert "Python" in doc and "Backend Engineer" in doc and "5 years" in doc
    assert "Jane Doe" not in doc  # identity must not enter the vector
    assert "jane@example.com" not in doc


# --- ranking --------------------------------------------------------------


def test_search_ranks_relevant_candidate_first(index):
    """A backend query surfaces a backend candidate, not cloud or frontend.

    With no experience constraint this is pure semantic similarity, so the two
    backend candidates tie on topic; the senior-vs-junior distinction is the
    experience constraint's job (tested separately below).
    """
    results = index.search("Python developer with Docker")
    assert results[0].candidate_id in {"backend_sr", "backend_jr"}
    assert {"cloud_sr", "frontend"}.isdisjoint(
        {results[0].candidate_id}
    )


def test_cloud_query_surfaces_cloud_engineer(index):
    results = index.search("Cloud engineer with 5 years")
    assert results[0].candidate_id == "cloud_sr"


def test_results_are_sorted_descending(index):
    results = index.search("Python backend Docker")
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_experience_constraint_downranks_underqualified(index):
    """The junior has the right skills but not the years."""
    results = index.search("Python developer with 5 years")
    by_id = {r.candidate_id: r for r in results}
    assert by_id["backend_sr"].experience_factor == 1.0
    assert by_id["backend_jr"].experience_factor < 1.0
    assert by_id["backend_sr"].score > by_id["backend_jr"].score


def test_underqualified_is_downranked_not_dropped(index):
    """A near-miss must still be visible to the recruiter."""
    ids = {r.candidate_id for r in index.search("Python developer with 5 years")}
    assert "backend_jr" in ids


def test_no_years_constraint_gives_everyone_full_factor(index):
    for result in index.search("Python Docker"):
        assert result.experience_factor == 1.0


def test_unknown_experience_is_penalised_not_dropped():
    idx = CandidateSearchIndex(AxisEmbedder())
    idx.build(
        {
            "known": Resume(skills=["Python", "Docker"], total_experience_years=6.0),
            "unknown": Resume(skills=["Python", "Docker"], total_experience_years=None),
        }
    )
    by_id = {r.candidate_id: r for r in idx.search("Python Docker with 5 years")}
    assert by_id["unknown"].experience_factor == pytest.approx(0.85)
    assert by_id["known"].experience_factor == 1.0


def test_reasons_explain_the_ranking(index):
    result = index.search("Cloud engineer with 5 years")[0]
    joined = " ".join(result.reasons)
    assert "experience" in joined and "semantic match" in joined


def test_top_k_limits_results(index):
    assert len(index.search("Python", top_k=2)) == 2


# --- edge cases -----------------------------------------------------------


def test_empty_index_returns_no_results():
    idx = CandidateSearchIndex(AxisEmbedder())
    idx.build({})
    assert idx.search("anything") == []
    assert len(idx) == 0


def test_empty_query_returns_no_results(index):
    assert index.search("") == []
    assert index.search("   ") == []


def test_empty_resume_is_skipped_at_build():
    idx = CandidateSearchIndex(AxisEmbedder())
    idx.build({"real": Resume(skills=["Python"]), "empty": Resume()})
    assert len(idx) == 1


def test_ranking_is_deterministic(index):
    first = [r.candidate_id for r in index.search("Python cloud engineer")]
    for _ in range(5):
        assert [r.candidate_id for r in index.search("Python cloud engineer")] == first


def test_numpy_and_pure_python_paths_agree(index):
    """The optimisation must not change any score - only the speed."""
    query = "Python developer with 5 years"
    fast = {r.candidate_id: r.score for r in index.search(query)}

    index._matrix = None  # force the pure-Python fallback
    slow = {r.candidate_id: r.score for r in index.search(query)}

    assert set(fast) == set(slow)
    for cid in fast:
        assert fast[cid] == pytest.approx(slow[cid], abs=1e-4)


def test_score_is_semantic_times_experience(index):
    for result in index.search("Python developer with 5 years"):
        assert result.score == pytest.approx(
            round(result.semantic_score * result.experience_factor, 4)
        )


# --- accuracy metrics (pure) ---------------------------------------------


def test_metrics_perfect_ranking():
    from recruiter.evals.search_eval import evaluate_ranking

    m = evaluate_ranking(["a", "b", "c", "d"], frozenset({"a", "b"}), k=2)
    assert m.hit_at_1 is True
    assert m.precision_at_k == 1.0
    assert m.recall_at_k == 1.0
    assert m.reciprocal_rank == 1.0


def test_metrics_relevant_lower_down():
    from recruiter.evals.search_eval import evaluate_ranking

    m = evaluate_ranking(["x", "y", "a"], frozenset({"a"}), k=3)
    assert m.hit_at_1 is False
    assert m.reciprocal_rank == pytest.approx(1 / 3)
    assert m.recall_at_k == 1.0


def test_metrics_no_relevant_found():
    from recruiter.evals.search_eval import evaluate_ranking

    m = evaluate_ranking(["x", "y"], frozenset({"a"}), k=2)
    assert m.reciprocal_rank == 0.0
    assert m.recall_at_k == 0.0


def test_metrics_empty_ranking_does_not_crash():
    from recruiter.evals.search_eval import evaluate_ranking

    m = evaluate_ranking([], frozenset({"a"}), k=3)
    assert m.hit_at_1 is False
    assert m.reciprocal_rank == 0.0


# --- eval corpus integrity -----------------------------------------------


def test_every_relevant_id_exists_in_the_candidate_pool():
    from recruiter.evals.search_cases import SEARCH_CANDIDATES, SEARCH_QUERIES

    for case in SEARCH_QUERIES:
        unknown = case.relevant - set(SEARCH_CANDIDATES)
        assert not unknown, f"{case.query!r} references unknown ids {unknown}"


def test_corpus_is_diverse_enough():
    from recruiter.evals.search_cases import SEARCH_CANDIDATES, SEARCH_QUERIES

    assert len(SEARCH_CANDIDATES) >= 10
    assert len(SEARCH_QUERIES) >= 5
    assert any(c.query.lower().find("year") >= 0 for c in SEARCH_QUERIES)
