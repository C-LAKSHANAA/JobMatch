import math
from collections.abc import Mapping, Sequence


def _validate_k(k: int) -> None:
    if k < 1:
        raise ValueError("k must be at least 1")


def hit_at_k(
    ranked_job_ids: Sequence[int],
    relevance: Mapping[int, int],
    k: int = 5,
) -> float:
    _validate_k(k)
    return float(any(relevance.get(job_id, 0) > 0 for job_id in ranked_job_ids[:k]))


def mrr_at_k(
    ranked_job_ids: Sequence[int],
    relevance: Mapping[int, int],
    k: int = 10,
) -> float:
    _validate_k(k)
    for rank, job_id in enumerate(ranked_job_ids[:k], start=1):
        if relevance.get(job_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    ranked_job_ids: Sequence[int],
    relevance: Mapping[int, int],
    k: int = 10,
) -> float:
    _validate_k(k)

    def gain(value: int) -> float:
        return (2**value) - 1

    actual_dcg = sum(
        gain(relevance.get(job_id, 0)) / math.log2(rank + 1)
        for rank, job_id in enumerate(ranked_job_ids[:k], start=1)
    )
    ideal_relevances = sorted(relevance.values(), reverse=True)[:k]
    ideal_dcg = sum(
        gain(value) / math.log2(rank + 1)
        for rank, value in enumerate(ideal_relevances, start=1)
    )
    return actual_dcg / ideal_dcg if ideal_dcg else 0.0


def evaluate_ranking(
    ranked_job_ids: Sequence[int],
    relevance: Mapping[int, int],
) -> dict[str, float]:
    return {
        "Hit@5": hit_at_k(ranked_job_ids, relevance),
        "MRR@10": mrr_at_k(ranked_job_ids, relevance),
        "nDCG@10": ndcg_at_k(ranked_job_ids, relevance),
    }


def mean_metrics(
    rankings: Mapping[int, Sequence[int]],
    judgments: Mapping[int, Mapping[int, int]],
) -> dict[str, float]:
    evaluated = [
        evaluate_ranking(rankings[query_id], judgments[query_id])
        for query_id in rankings
        if query_id in judgments
    ]
    if not evaluated:
        raise ValueError("No matching query judgments are available")
    metric_names = evaluated[0].keys()
    return {
        metric: sum(row[metric] for row in evaluated) / len(evaluated)
        for metric in metric_names
    }
