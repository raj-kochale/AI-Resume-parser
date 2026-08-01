"""Measure semantic-search accuracy and benchmark retrieval.

    uv run python scripts/eval_search.py
    uv run python scripts/eval_search.py --verbose   # show each query's ranking

Builds a live index over the labelled corpus (`recruiter.evals.search_cases`),
runs each recruiter query, and reports IR metrics plus timing. Exits non-zero if
mean reciprocal rank falls below the gate.

Costs one batched embedding call to build the index, plus one per query.
"""

import argparse
import statistics
import sys
import time

from recruiter.adapters.embeddings import CachingEmbeddingProvider, GeminiEmbeddingProvider
from recruiter.config import get_settings
from recruiter.evals import SEARCH_CANDIDATES, SEARCH_QUERIES, evaluate_ranking
from recruiter.observability import setup_logging
from recruiter.services.candidate_search import CandidateSearchIndex

#: The bar. MRR below this means the first relevant candidate is, on average,
#: not near the top - the search is not doing its job.
MRR_GATE = 0.75


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--log-level", default="ERROR")
    args = parser.parse_args(argv)

    setup_logging(args.log_level)
    embedder = CachingEmbeddingProvider(GeminiEmbeddingProvider(settings=get_settings()))
    index = CandidateSearchIndex(embedder)

    build_start = time.perf_counter()
    index.build(SEARCH_CANDIDATES)
    build_ms = (time.perf_counter() - build_start) * 1000

    metrics = []
    latencies = []
    print(f"  indexed {len(index)} candidates in {build_ms:.0f} ms\n")
    print(f"  {'MRR':>4} {'P@3':>4} {'R@3':>4}  query")
    print("  " + "-" * 64)

    for case in SEARCH_QUERIES:
        start = time.perf_counter()
        results = index.search(case.query, top_k=len(SEARCH_CANDIDATES))
        latencies.append((time.perf_counter() - start) * 1000)

        ranked_ids = [r.candidate_id for r in results]
        m = evaluate_ranking(ranked_ids, case.relevant, k=3)
        metrics.append(m)

        flag = " " if m.reciprocal_rank == 1.0 else ("." if m.hit_at_1 else "!")
        print(f"{flag} {m.reciprocal_rank:4.2f} {m.precision_at_k:4.2f} "
              f"{m.recall_at_k:4.2f}  {case.query}")
        if args.verbose:
            for rank, r in enumerate(results[:4], start=1):
                mark = "*" if r.candidate_id in case.relevant else " "
                print(f"        {mark}{rank}. {r.candidate_id:14s} "
                      f"score={r.score:.3f}  {'; '.join(r.reasons)}")

    mrr = statistics.mean(m.reciprocal_rank for m in metrics)
    hit1 = statistics.mean(1.0 if m.hit_at_1 else 0.0 for m in metrics)
    p3 = statistics.mean(m.precision_at_k for m in metrics)
    r3 = statistics.mean(m.recall_at_k for m in metrics)

    print("\n" + "=" * 66)
    print(f"  queries {len(metrics)}   MRR {mrr:.3f}   hit@1 {hit1:.0%}   "
          f"P@3 {p3:.2f}   R@3 {r3:.2f}")

    # --- retrieval benchmark ---------------------------------------------
    # Query latency above includes the query-embedding API round-trip. The
    # ranking maths itself is what the normalise-once optimisation targets, so
    # benchmark it in isolation and at scale.
    _benchmark_ranking(embedder)

    print(f"  query latency (incl. embed): mean {statistics.mean(latencies):.0f} ms")
    print(f"  gate MRR {MRR_GATE}  ->  {'PASS' if mrr >= MRR_GATE else 'FAIL'}")
    print("=" * 66)
    return 0 if mrr >= MRR_GATE else 1


def _time_ranking(index, query: str, runs: int = 20) -> float:
    index.search(query)  # warm the query-embedding cache
    start = time.perf_counter()
    for _ in range(runs):
        index.search(query)
    return (time.perf_counter() - start) / runs * 1000


def _benchmark_ranking(embedder) -> None:
    """Rank a ~1000-candidate pool, numpy vs pure Python.

    Every document is one of the 12 originals, so all embeddings are cache hits -
    this isolates the ranking maths from the embedding API and shows what the
    vectorised path actually buys.
    """
    big = {f"c{i}": SEARCH_CANDIDATES[key]
           for i, key in enumerate(list(SEARCH_CANDIDATES) * 84)}  # ~1000
    index = CandidateSearchIndex(embedder)
    index.build(big)
    query = "Python developer with Docker"

    fast = _time_ranking(index, query)
    matrix, index._matrix = index._matrix, None  # force the pure-Python path
    slow = _time_ranking(index, query)
    index._matrix = matrix

    speedup = f"{slow / fast:.0f}x faster" if fast else ""
    print(f"  ranking {len(index)} candidates (cached embeds): "
          f"numpy {fast:.2f} ms  vs  pure-Python {slow:.1f} ms  {speedup}")


if __name__ == "__main__":
    raise SystemExit(main())
