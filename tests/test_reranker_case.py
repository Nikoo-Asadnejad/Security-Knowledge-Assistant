from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from security_rag.evaluation.reranker_case import RerankerCase, score_case


@pytest.fixture
def case():
    return RerankerCase.model_validate_json(Path("evaluation/api-key-rotation.json").read_text())


def test_reports_commenter_order_as_failure_instead_of_assuming_procedure_wins(case):
    reranker = Mock()
    reranker.score.return_value = [-3.76, -5.0, -7.37, -2.0]
    result = score_case(case, case.queries[0], reranker)
    assert [p["id"] for p in result["ranking"]] == [
        "immediate-revocation-decoy",
        "definition",
        "recommendation",
        "procedure",
    ]
    assert result["expected_best_rank"] == 4
    assert result["mrr"] == 0.25
    assert not result["top_1_correct"]
    assert result["procedure_margin_over_best_decoy"] == pytest.approx(-5.37)
    assert not result["procedure_strictly_beats_all_decoys"]
    reranker.score.assert_called_once_with(case.queries[0], [p.text for p in case.passages])


def test_procedure_win_and_ties_are_distinguished(case):
    reranker = Mock()
    reranker.score.return_value = [-4.0, -3.0, 1.0, -2.0]
    assert score_case(case, case.queries[0], reranker)["top_1_correct"]
    reranker.score.return_value = [-4.0, -3.0, 1.0, 1.0]
    result = score_case(case, case.queries[0], reranker)
    assert result["top_1_correct"]  # Original order is the declared tie break.
    assert not result["procedure_strictly_beats_all_decoys"]


@pytest.mark.parametrize("scores", [[1.0], [1.0, 2.0, float("nan"), 4.0]])
def test_invalid_scores_cannot_be_reported_as_rankings(case, scores):
    reranker = Mock()
    reranker.score.return_value = scores
    with pytest.raises(ValueError, match="Invalid reranker scores"):
        score_case(case, case.queries[0], reranker)


def test_case_rejects_missing_gold_and_duplicate_passages(case):
    with pytest.raises(ValidationError):
        RerankerCase.model_validate({**case.model_dump(), "expected_best_id": "missing"})
    with pytest.raises(ValidationError):
        RerankerCase.model_validate(
            {
                **case.model_dump(),
                "passages": [case.passages[0].model_dump(), case.passages[0].model_dump()],
            }
        )
