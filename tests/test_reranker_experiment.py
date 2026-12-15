import pytest

from security_rag.evaluation.reranker_experiment import _fused_order, _ordered_pool, _score_order


def test_score_ties_preserve_hybrid_order():
    assert _score_order([-1.0, 0.5, 0.5, 0.2], 4) == [1, 2, 3, 0]


@pytest.mark.parametrize("scores", [[0.5], [0.5, float("nan")], [0.5, float("inf")]])
def test_invalid_scores_cannot_be_ranked(scores):
    with pytest.raises(ValueError, match="Invalid benchmark reranker scores"):
        _score_order(scores, 2)


def test_fusion_uses_both_ranks_and_breaks_ties_by_hybrid_order():
    assert _fused_order([2, 1, 0]) == [0, 2, 1]
    assert _fused_order([0, 1, 2]) == [0, 1, 2]


def test_frozen_pool_uses_archived_order_and_rejects_a_mismatched_top_three():
    first, second = object(), object()
    row = {
        "id": "q01",
        "retrieval": {
            "hybrid": {
                "candidate_ids": ["b", "a"],
                "final": [{"id": "b"}, {"id": "a"}],
            }
        },
    }
    pool = _ordered_pool(row, {"a": first, "b": second})
    assert [candidate.child for candidate in pool] == [second, first]
    row["retrieval"]["hybrid"]["final"].reverse()
    with pytest.raises(ValueError, match="Invalid archived hybrid candidate order"):
        _ordered_pool(row, {"a": first, "b": second})
