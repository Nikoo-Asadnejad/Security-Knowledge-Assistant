import json
from pathlib import Path

import pytest

from security_rag.core.application.ports import Candidate
from security_rag.evaluation.dataset import Evidence, Question
from security_rag.evaluation.metrics import retrieval_metrics
from security_rag.evaluation.runner import summarize
from security_rag.infrastructure.markdown_chunker import MarkdownChunker

FIXTURES = Path(__file__).parent / "fixtures" / "retrieval_metrics"


def metric_cases(metric):
    cases = json.loads((FIXTURES / f"{metric}.json").read_text())
    return [pytest.param(case, id=case["id"]) for case in cases]


@pytest.fixture
def score_case(tokenizer, make_document):
    headings = (
        "### Controls",
        "#### Control details",
        "#### Control examples",
        "### Validation",
        "### Overview",
        "### Examples",
        "### Hardening",
    )
    document = make_document("".join(f"{heading}\nFixture text.\n\n" for heading in headings))
    chunks = MarkdownChunker(tokenizer).chunk(document)
    children = {child.heading_path[-1]: child for child in chunks.children}

    def score(case):
        evidence = [
            Evidence(
                file_name=children[name].file_name,
                heading_path=(name,),
                quote="Fixture text.",
                grade=case.get("grades", {}).get(name, 1),
            )
            for name in case["evidence"]
        ]
        question = Question(
            id=case["id"],
            category="semantic" if evidence else "insufficient_evidence",
            question="Which sections contain supporting evidence?",
            evidence=evidence,
            expected_facts=["Fixture text."],
        )
        ranked = [Candidate(children[name], 1.0) for name in case["ranked"]]
        return retrieval_metrics(question, ranked, ranked)

    return score


@pytest.mark.parametrize("case", metric_cases("recall_at_3"))
def test_recall_at_3(case, score_case):
    metrics = score_case(case)
    assert metrics["recall_at_3"] == case["expected"]
    assert metrics["candidate_recall"] == case["candidate_recall"]


@pytest.mark.parametrize("case", metric_cases("precision_at_3"))
def test_precision_at_3(case, score_case):
    assert score_case(case)["precision_at_3"] == case["expected"]


@pytest.mark.parametrize("case", metric_cases("hit_rate_at_3"))
def test_hit_rate_at_3(case, score_case):
    assert score_case(case)["hit_rate_at_3"] == case["expected"]


@pytest.mark.parametrize("case", metric_cases("mrr_at_3"))
def test_reciprocal_rank_at_3(case, score_case):
    assert score_case(case)["mrr_at_3"] == case["expected"]


@pytest.mark.parametrize("case", metric_cases("ndcg_at_3"))
def test_ndcg_at_3(case, score_case):
    score = score_case(case)["ndcg_at_3"]
    if case["expected"] is None:
        assert score is None
    else:
        assert score == pytest.approx(case["expected"])


@pytest.mark.parametrize(("metric", "expected"), [("hit_rate_at_3", 0.5), ("mrr_at_3", 11 / 24)])
def test_summary_uses_successful_labeled_questions(score_case, metric, expected):
    cases = json.loads((FIXTURES / f"{metric}.json").read_text())
    runs = [
        {"retrieval": {"dense": {"metrics": score_case(case), "stage_ms": 0, "pipeline_ms": 0}}}
        for case in cases
    ]
    runs.append({"retrieval": {}, "retrieval_error_type": "RuntimeError"})
    summary = summarize(runs)["dense"]
    assert summary["questions"] == 5
    assert summary["scored_questions"] == 4
    assert summary["errors"] == 1
    assert summary[metric] == pytest.approx(expected)
