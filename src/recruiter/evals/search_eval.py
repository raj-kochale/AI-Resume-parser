"""Accuracy metrics for ranked search results. Pure - no embeddings here.

Standard information-retrieval measures, so "measure search accuracy" is a
number, not a vibe:

  - hit@1        was the top result relevant? (the recruiter's first glance)
  - precision@k  fraction of the top k that are relevant
  - recall@k     fraction of all relevant candidates found in the top k
  - reciprocal rank  1 / rank of the first relevant result (0 if none); its
                     mean across queries is MRR, the headline number
"""

from dataclasses import dataclass

__all__ = ["QueryMetrics", "evaluate_ranking"]


@dataclass(slots=True)
class QueryMetrics:
    query: str
    hit_at_1: bool
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    k: int


def evaluate_ranking(
    ranked_ids: list[str], relevant: frozenset[str], k: int = 3
) -> QueryMetrics:
    """Score one ranked list against its relevant set."""
    top_k = ranked_ids[:k]
    hits_in_k = sum(1 for cid in top_k if cid in relevant)

    reciprocal = 0.0
    for position, cid in enumerate(ranked_ids, start=1):
        if cid in relevant:
            reciprocal = 1.0 / position
            break

    return QueryMetrics(
        query="",
        hit_at_1=bool(ranked_ids) and ranked_ids[0] in relevant,
        precision_at_k=hits_in_k / k if k else 0.0,
        recall_at_k=hits_in_k / len(relevant) if relevant else 0.0,
        reciprocal_rank=reciprocal,
        k=k,
    )
