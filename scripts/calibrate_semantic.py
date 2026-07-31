"""Re-derive SEMANTIC_Z_THRESHOLD for the current embedding model.

The threshold in `domain.similarity` is a property of the embedding model, not
a universal constant. Changing the model, the task type or the dimensionality
invalidates it. Run this to re-measure:

    uv run python scripts/calibrate_semantic.py

It prints the lowest true-match z-score and the highest false-positive z-score.
Set the threshold between them, nearer the false-positive side - a wrong
"candidate has this skill" is worse than a missed synonym, because the string
matcher already catches the obvious cases.

Costs one embedding call. Needs GOOGLE_API_KEY.
"""

from recruiter.adapters.embeddings import (
    CachingEmbeddingProvider,
    GeminiEmbeddingProvider,
)
from recruiter.config import get_settings
from recruiter.domain.similarity import (
    NULL_BASELINE_SKILLS,
    SEMANTIC_Z_THRESHOLD,
    cosine,
    null_statistics,
    z_score,
)

#: (requirement, candidate skills, should_match). Extend with real cases that
#: the current threshold gets wrong - that is what makes this a regression net
#: rather than a one-off measurement.
CASES: list[tuple[str, list[str], bool]] = [
    ("React", ["component-based frontend UI development"], True),
    ("Kubernetes", ["container orchestration with K8s"], True),
    ("Data structure implementation", ["Data Structures and Algorithms"], True),
    ("Object-oriented design principles", ["Object Oriented Programming"], True),
    ("Basic algorithm development", ["Algorithms", "Competitive Programming"], True),
    ("programming language such as Java, Python, C++", ["Python", "C++"], True),
    ("React", ["baking sourdough bread"], False),
    ("Kubernetes", ["customer service", "retail sales"], False),
    ("Data structure implementation", ["Microsoft Excel", "PowerPoint"], False),
    ("Object-oriented design principles", ["graphic design in Photoshop"], False),
]

FRAME = "skill: {}"


def main() -> int:
    settings = get_settings()
    embedder = CachingEmbeddingProvider(GeminiEmbeddingProvider(settings=settings))

    baseline_vecs = embedder.embed(
        [FRAME.format(s) for s in NULL_BASELINE_SKILLS], kind="document"
    )

    lowest_true = float("inf")
    highest_false = float("-inf")

    print(f"model={settings.embedding_model} dims={settings.embedding_dimensions} "
          f"(query/document asymmetric)\n")
    print(f"{'z':>7}  {'want':5}  requirement -> candidate skills")
    print("-" * 78)

    for requirement, skills, should_match in CASES:
        req_vec = embedder.embed([FRAME.format(requirement)], kind="query")[0]
        skill_vecs = embedder.embed(
            [FRAME.format(s) for s in skills], kind="document"
        )

        best = max(cosine(req_vec, vec) for vec in skill_vecs)
        mean, stdev = null_statistics(req_vec, baseline_vecs)
        score = z_score(best, mean, stdev)

        if should_match:
            lowest_true = min(lowest_true, score)
        else:
            highest_false = max(highest_false, score)

        flag = "MATCH" if should_match else "NO"
        print(f"{score:7.2f}  {flag:5}  {requirement[:34]:36s} -> {skills[0][:30]}")

    print("-" * 78)
    print(f"lowest true match  : {lowest_true:.2f}")
    print(f"highest false match: {highest_false:.2f}")
    print(f"margin             : {lowest_true - highest_false:+.2f}")
    print(f"current threshold  : {SEMANTIC_Z_THRESHOLD}")

    if lowest_true <= highest_false:
        print("\nFAIL: no threshold separates these cases. The model, task_type "
              "or framing needs changing - not the threshold.")
        return 1
    if not highest_false < SEMANTIC_Z_THRESHOLD < lowest_true:
        midpoint = (lowest_true + highest_false) / 2
        print(f"\nWARN: threshold sits outside the separating band. "
              f"Consider {midpoint:.1f}.")
        return 1
    print("\nOK: current threshold separates all cases.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
