"""Score ranked child chunks against section-level evidence judgments."""

from collections.abc import Iterable, Sequence
from math import log2
from statistics import mean

from security_rag.core.application.ports import Candidate
from security_rag.core.application.search import RESULT_LIMIT
from security_rag.core.domain.lexical import identifiers, lexical_text
from security_rag.evaluation.dataset import Question

RETRIEVAL_METRICS = (
    "candidate_recall",
    "recall_at_3",
    "precision_at_3",
    "hit_rate_at_3",
    "mrr_at_3",
    "ndcg_at_3",
    "exact_code_hit_at_3",
)


def mean_retrieval_metrics(scores: Sequence[dict[str, float | None]]) -> dict[str, float | None]:
    averages = {}
    for metric in RETRIEVAL_METRICS:
        values = [value for score in scores if (value := score.get(metric)) is not None]
        averages[metric] = mean(values) if values else None
    return averages


def _dcg(grades: Iterable[int]) -> float:
    return sum((2**grade - 1) / log2(rank + 1) for rank, grade in enumerate(grades, 1))


def retrieval_metrics(
    question: Question, candidates: list[Candidate], final: list[Candidate]
) -> dict[str, float | None]:
    def matching_sections(hit: Candidate) -> set[int]:
        return {i for i, label in enumerate(question.evidence) if label.matches(hit.child)}

    top = final[:RESULT_LIMIT]
    ranked_sections = [matching_sections(hit) for hit in top]
    found: set[int] = set()
    new_sections = []
    for sections in ranked_sections:
        new_sections.append(sections - found)
        found.update(sections)
    candidate_sections = set().union(*(matching_sections(hit) for hit in candidates))
    count = len(question.evidence)
    reciprocal_rank = next(
        (1 / rank for rank, sections in enumerate(ranked_sections, 1) if sections), 0.0
    )
    grades = [label.grade for label in question.evidence]
    ideal_dcg = _dcg(sorted(grades, reverse=True)[:RESULT_LIMIT])
    dcg = _dcg(max((grades[i] for i in sections), default=0) for sections in new_sections)
    return {
        "candidate_recall": len(candidate_sections) / count if count else None,
        "recall_at_3": len(found) / count if count else None,
        "precision_at_3": sum(bool(sections) for sections in new_sections) / RESULT_LIMIT
        if count
        else None,
        "hit_rate_at_3": float(bool(found)) if count else None,
        "mrr_at_3": reciprocal_rank if count else None,
        "ndcg_at_3": dcg / ideal_dcg if ideal_dcg else None,
        "exact_code_hit_at_3": float(
            any(
                sections and question.exact_code in identifiers(lexical_text(hit.child))
                for hit, sections in zip(top, ranked_sections, strict=True)
            )
        )
        if question.exact_code
        else None,
    }
