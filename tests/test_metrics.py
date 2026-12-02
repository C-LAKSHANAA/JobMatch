import pytest

from eval.metrics import evaluate_ranking, hit_at_k, mean_metrics, mrr_at_k, ndcg_at_k


def test_hit_at_5_requires_a_relevant_job_within_first_five() -> None:
    relevance = {6: 2}

    assert hit_at_k([1, 2, 3, 4, 5, 6], relevance) == 0.0
    assert hit_at_k([1, 2, 3, 4, 6, 5], relevance) == 1.0


def test_mrr_at_10_uses_first_binary_relevant_rank() -> None:
    assert mrr_at_k([1, 2, 3, 4], {2: 1, 4: 2}) == 0.5
    assert mrr_at_k([1, 2], {1: 0, 2: 0}) == 0.0


def test_ndcg_at_10_uses_graded_gains_and_ideal_order() -> None:
    relevance = {10: 2, 20: 1, 30: 0}

    assert ndcg_at_k([10, 20, 30], relevance) == pytest.approx(1.0)
    assert ndcg_at_k([20, 10, 30], relevance) < 1.0
    assert ndcg_at_k([10], {10: 0}) == 0.0


def test_mean_metrics_averages_only_queries_with_judgments() -> None:
    metrics = mean_metrics(
        {1: [10, 20], 2: [30], 3: [40]},
        {1: {10: 2, 20: 0}, 2: {30: 0}},
    )

    assert metrics == {"Hit@5": 0.5, "MRR@10": 0.5, "nDCG@10": 0.5}


def test_metrics_reject_non_positive_k() -> None:
    with pytest.raises(ValueError, match="k must be at least 1"):
        hit_at_k([1], {1: 1}, k=0)


def test_evaluate_ranking_returns_all_requested_metrics() -> None:
    assert evaluate_ranking([3, 1, 2], {1: 2}) == {
        "Hit@5": 1.0,
        "MRR@10": 0.5,
        "nDCG@10": pytest.approx(1 / 1.584962500721156),
    }
