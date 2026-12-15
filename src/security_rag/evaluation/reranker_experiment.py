"""Compare cross-encoder inputs, model sizes, and rank fusion on frozen pools."""

import hashlib
import json
from datetime import UTC, datetime
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter

from security_rag.bootstrap import _chunker
from security_rag.config import Settings
from security_rag.core.application.ports import Candidate
from security_rag.core.application.search import CANDIDATE_LIMIT, RESULT_LIMIT
from security_rag.core.domain.chunks import ChildChunk
from security_rag.evaluation.dataset import Question, dataset_hash, load_dataset
from security_rag.evaluation.metrics import mean_retrieval_metrics, retrieval_metrics
from security_rag.infrastructure.embeddings.fastembed.reranker import CrossEncoder
from security_rag.infrastructure.files import load_documents

MODELS = {
    "l6": "Xenova/ms-marco-MiniLM-L-6-v2",
    "l12": "Xenova/ms-marco-MiniLM-L-12-v2",
}
RANK_CONSTANT = 60


def _score_order(scores: list[float], pool_size: int) -> list[int]:
    if len(scores) != pool_size or not all(isfinite(score) for score in scores):
        raise ValueError("Invalid benchmark reranker scores")
    return sorted(range(pool_size), key=lambda i: (-scores[i], i))


def _fused_order(model_order: list[int]) -> list[int]:
    model_ranks = {i: rank for rank, i in enumerate(model_order, 1)}
    return sorted(
        model_order,
        key=lambda i: (
            -(1 / (RANK_CONSTANT + i + 1) + 1 / (RANK_CONSTANT + model_ranks[i])),
            i,
        ),
    )


def _ordered_pool(row: dict, children: dict[str, ChildChunk]) -> list[Candidate]:
    run = row["retrieval"]["hybrid"]
    ids = run["candidate_ids"]
    if (
        len(ids) > CANDIDATE_LIMIT
        or len(set(ids)) != len(ids)
        or any(child_id not in children for child_id in ids)
        or ids[:RESULT_LIMIT] != [hit["id"] for hit in run["final"]]
    ):
        raise ValueError(f"Invalid archived hybrid candidate order for {row['id']}")
    return [Candidate(children[child_id], 0.0) for child_id in ids]


def _ranked_result(question: Question, pool: list[Candidate], order: list[int]) -> dict:
    final = [pool[i] for i in order[:RESULT_LIMIT]]
    return {
        "top_child_ids": [str(hit.child.id) for hit in final],
        "metrics": retrieval_metrics(question, pool, final),
    }


def _summarize(rows: list[dict]) -> dict:
    return {
        name: _summarize_variant([row["runs"][name] for row in rows]) for name in rows[0]["runs"]
    }


def _summarize_variant(runs: list[dict]) -> dict:
    metrics = [run["metrics"] for run in runs if "metrics" in run]
    times = [run["scoring_ms"] for run in runs[1:] if "scoring_ms" in run]
    return {
        "questions": len(metrics),
        "scored_questions": sum(row["recall_at_3"] is not None for row in metrics),
        "errors": len(runs) - len(metrics),
        "scoring_ms_mean_after_first": mean(times) if times else None,
        **mean_retrieval_metrics(metrics),
    }


def run_experiment(
    settings: Settings, dataset_path: Path, baseline_path: Path, output: Path
) -> dict:
    dataset = load_dataset(dataset_path, settings.data_dir)
    digest = dataset_hash(dataset)
    raw = baseline_path.read_bytes()
    baseline = json.loads(raw)
    archived_rows = baseline["rows"]
    if (
        not baseline["completed"]
        or baseline["dataset_hash"] != digest
        or baseline["source_hashes"] != dataset.source_hashes
        or baseline["candidate_limit"] != CANDIDATE_LIMIT
        or baseline["final_limit"] != RESULT_LIMIT
        or baseline["environment"]["reranker_model"] != MODELS["l6"]
        or [(row["id"], row["question"]) for row in archived_rows]
        != [(question.id, question.question) for question in dataset.questions]
    ):
        raise ValueError("Archived report is incompatible with the experiment benchmark")

    chunker = _chunker(settings)
    if chunker.config_hash != baseline["environment"]["chunking_hash"]:
        raise ValueError("Local chunking configuration differs from the archived benchmark")
    children = {
        str(child.id): child
        for document in load_documents(settings.data_dir)
        for child in chunker.chunk(document).children
    }
    if len(children) != baseline["environment"]["indexed_children"]:
        raise ValueError("Local child count differs from the archived benchmark")
    pools = [_ordered_pool(row, children) for row in archived_rows]
    rows = [
        {
            "id": question.id,
            "candidate_ids": archived["retrieval"]["hybrid"]["candidate_ids"],
            "runs": {"hybrid": _ranked_result(question, pool, list(range(len(pool))))},
        }
        for question, archived, pool in zip(dataset.questions, archived_rows, pools, strict=True)
    ]

    for model_key, model_name in MODELS.items():
        reranker = CrossEncoder(settings.model_copy(update={"reranker_model": model_name}))
        for question, pool, row in zip(dataset.questions, pools, rows, strict=True):
            for form in ("context", "body"):
                name = f"{model_key}_{form}"
                texts = [
                    hit.child.embedding_text if form == "context" else hit.child.text
                    for hit in pool
                ]
                started = perf_counter()
                try:
                    scores = reranker.score(question.question, texts) if texts else []
                    order = _score_order(scores, len(pool))
                except Exception as exc:
                    row["runs"][name] = {"error_type": type(exc).__name__}
                    if form == "context":
                        row["runs"][f"{name}_fused"] = row["runs"][name]
                    continue
                elapsed = (perf_counter() - started) * 1000
                row["runs"][name] = {
                    **_ranked_result(question, pool, order),
                    "model_scores_in_hybrid_order": scores,
                    "scoring_ms": elapsed,
                }
                if form == "context":
                    row["runs"][f"{name}_fused"] = {
                        **_ranked_result(question, pool, _fused_order(order)),
                        "scoring_ms": elapsed,
                    }

    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "baseline_sha256": hashlib.sha256(raw).hexdigest(),
        "dataset_version": dataset.version,
        "dataset_hash": digest,
        "chunking_hash": chunker.config_hash,
        "indexed_children": len(children),
        "models": MODELS,
        "fusion_rank_constant": RANK_CONSTANT,
        "timing_policy": "CPU model scoring and score sorting; fused runs reuse model scores; "
        "means exclude the first question and omit encoding and retrieval",
        "versions": {
            package: version(package) for package in ("fastembed", "onnxruntime", "tokenizers")
        },
        "baseline_top_three_reproduced": {
            row["id"]: row["runs"]["l6_context"].get("top_child_ids")
            == [hit["id"] for hit in archived["retrieval"]["hybrid_reranked"]["final"]]
            for row, archived in zip(rows, archived_rows, strict=True)
        },
        "rows": rows,
        "summary": _summarize(rows),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(output)
    return report
