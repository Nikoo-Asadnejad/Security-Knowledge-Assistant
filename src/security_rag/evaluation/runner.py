"""Compare fixed retrieval variants and export answers for evidence-based review."""

from collections.abc import Callable
from math import isfinite
from statistics import mean
from time import perf_counter

from security_rag.core.application.answer import AnswerResult
from security_rag.core.application.ports import Candidate, QueryEncoder, Reranker, SearchFilters
from security_rag.core.domain.lexical import identifiers, lexical_text
from security_rag.evaluation.dataset import Dataset, Question, dataset_hash
from security_rag.infrastructure.persistence.qdrant import QdrantSearchIndex

MODES = ("dense", "bm25", "hybrid", "hybrid_reranked")


def retrieval_metrics(
    question: Question, candidates: list[Candidate], final: list[Candidate]
) -> dict:
    def covered(hits: list[Candidate]) -> set[int]:
        return {
            i
            for i, label in enumerate(question.evidence)
            if any(label.matches(hit.child) for hit in hits)
        }

    count = len(question.evidence)
    first = next((rank for rank, hit in enumerate(final[:3], 1) if covered([hit])), None)
    return {
        "candidate_recall": len(covered(candidates)) / count if count else None,
        "recall_at_3": len(covered(final[:3])) / count if count else None,
        "mrr_at_3": (1 / first if first else 0.0) if count else None,
        "exact_code_hit_at_3": float(
            any(
                question.exact_code in identifiers(lexical_text(hit.child))
                and any(label.matches(hit.child) for label in question.evidence)
                for hit in final[:3]
            )
        )
        if question.exact_code
        else None,
    }


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for mode in MODES:
        runs = [row["retrieval"][mode] for row in rows if mode in row["retrieval"]]
        summary[mode] = {
            "questions": len(runs),
            "errors": len(rows) - len(runs),
            "stage_ms_mean": mean(r["stage_ms"] for r in runs) if runs else None,
            "pipeline_ms_mean": mean(r["pipeline_ms"] for r in runs) if runs else None,
            **{
                metric: mean(values)
                if (
                    values := [
                        r["metrics"][metric] for r in runs if r["metrics"][metric] is not None
                    ]
                )
                else None
                for metric in ("candidate_recall", "recall_at_3", "mrr_at_3", "exact_code_hit_at_3")
            },
        }
    answers = [r["ask"] for r in rows if "ask" in r and "error_type" not in r["ask"]]
    negatives = [r for r in rows if "ask" in r and r["category"] == "insufficient_evidence"]
    positives = [r for r in rows if "ask" in r and r["category"] != "insufficient_evidence"]
    summary["ask"] = {
        "successful_requests": len(answers),
        "status_agreement_all_requests": sum(r["status_matches"] for r in answers)
        / len([r for r in rows if "ask" in r])
        if any("ask" in r for r in rows)
        else None,
        "errors": sum("error_type" in r.get("ask", {}) for r in rows),
        "status_agreement_successful_requests": mean(r["status_matches"] for r in answers)
        if answers
        else None,
        "appropriate_abstention_rate": mean(
            r["ask"].get("status_matches", False) for r in negatives
        )
        if negatives
        else None,
        "answerable_response_rate": mean(r["ask"].get("status_matches", False) for r in positives)
        if positives
        else None,
        "semantic_review": {
            field: {
                "reviewed": len(values),
                "pass_rate": mean(values) if values else None,
            }
            for field in ("correctness", "citation_support", "context_sufficient")
            for values in [
                [
                    r.get("review", {}).get(field)
                    for r in answers
                    if isinstance(r.get("review", {}).get(field), bool)
                ]
            ]
        },
    }
    return summary


def _hit(candidate: Candidate) -> dict:
    child = candidate.child
    return {
        "id": str(child.id),
        "parent_id": str(child.parent_id),
        "score": candidate.score,
        "file_name": child.file_name,
        "heading_path": list(child.heading_path),
        "source_url": child.source_url,
        "context_text": child.context_text,
    }


def evaluate(
    dataset: Dataset,
    encoder: QueryEncoder,
    index: QdrantSearchIndex,
    reranker: Reranker,
    *,
    ask: Callable[[str, SearchFilters], AnswerResult] | None = None,
    save: Callable[[dict], None] = lambda report: None,
    answer_context: Callable[[], str] = lambda: "",
) -> dict:
    report = {
        "dataset_version": dataset.version,
        "dataset_hash": dataset_hash(dataset),
        "source_hashes": dataset.source_hashes,
        "candidate_limit": 20,
        "final_limit": 3,
        "timing_policy": "sequential wall milliseconds; first question includes lazy loading; "
        "encoding shared by four modes; server RRF includes branch prefetches",
        "rows": [],
    }
    for question in dataset.questions:
        row = {
            "id": question.id,
            "category": question.category,
            "question": question.question,
            "expected_facts": question.expected_facts,
            "evidence": [e.model_dump() for e in question.evidence],
            "retrieval": {},
        }
        try:
            started = perf_counter()
            dense, sparse = encoder.encode_query(question.question)
            row["encoding_ms"] = (perf_counter() - started) * 1000
            pools = {}
            for mode in MODES:
                started = perf_counter()
                if mode == "hybrid_reranked":
                    pool = pools["hybrid"]
                    scores = (
                        reranker.score(
                            question.question, [hit.child.embedding_text for hit in pool]
                        )
                        if pool
                        else []
                    )
                    if len(scores) != len(pool) or not all(isfinite(s) for s in scores):
                        raise ValueError("Invalid evaluation reranker scores")
                    order = sorted(range(len(pool)), key=lambda i: (-scores[i], i))
                    final = [Candidate(pool[i].child, scores[i]) for i in order[:3]]
                else:
                    pool = index.candidates(
                        dense,
                        sparse if sparse.indices else None,
                        SearchFilters(),
                        limit=20,
                        mode=mode,
                    )
                    pools[mode] = pool
                    final = pool[:3]
                elapsed = (perf_counter() - started) * 1000
                row["retrieval"][mode] = {
                    "metrics": retrieval_metrics(question, pool, final),
                    "stage_ms": elapsed,
                    "pipeline_ms": row["encoding_ms"]
                    + elapsed
                    + (row["retrieval"]["hybrid"]["stage_ms"] if mode == "hybrid_reranked" else 0),
                    "candidate_ids": [str(hit.child.id) for hit in pool],
                    "final": [_hit(hit) for hit in final],
                }
        except Exception as exc:
            row["retrieval_error_type"] = type(exc).__name__
        if ask is not None:
            started = perf_counter()
            try:
                answer = ask(question.question, SearchFilters())
                expected_abstention = not question.evidence
                row["ask"] = {
                    **answer.model_dump(),
                    "expected_abstention": expected_abstention,
                    "citation_provenance_valid": True if answer.status == "answered" else None,
                    "status_matches": (answer.status == "insufficient_evidence")
                    == expected_abstention,
                    "review": {
                        "correctness": None,
                        "citation_support": None,
                        "context_sufficient": None,
                        "notes": "",
                    },
                }
            except Exception as exc:
                row["ask"] = {"error_type": type(exc).__name__}
            row["ask"]["context_text"] = answer_context()
            row["ask"]["total_ms"] = (perf_counter() - started) * 1000
        report["rows"].append(row)
        report["summary"] = summarize(report["rows"])
        report["completed"] = len(report["rows"]) == len(dataset.questions)
        save(report)
    return report
