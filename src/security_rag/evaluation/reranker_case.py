"""Score a fixed synthetic candidate set without retrieval or corpus writes."""

import hashlib
import json
from datetime import UTC, datetime
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from security_rag.config import Settings
from security_rag.core.application.ports import Reranker
from security_rag.infrastructure.embeddings.fastembed.reranker import CrossEncoder


class Passage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    answers_question: bool


class RerankerCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    version: str
    provenance: str
    queries: list[str] = Field(min_length=1)
    passages: list[Passage] = Field(min_length=2)
    expected_best_id: str
    models: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_expected_passage(self) -> Self:
        ids = [p.id for p in self.passages]
        if len(set(ids)) != len(ids):
            raise ValueError("Passage IDs must be unique")
        if [p.id for p in self.passages if p.answers_question] != [self.expected_best_id]:
            raise ValueError("Exactly one passage must answer the question and be expected best")
        if any(not q.strip() for q in self.queries):
            raise ValueError("Queries cannot be blank")
        return self


def score_case(case: RerankerCase, query: str, reranker: Reranker) -> dict:
    started = perf_counter()
    scores = reranker.score(query, [p.text for p in case.passages])
    elapsed = (perf_counter() - started) * 1000
    if len(scores) != len(case.passages) or not all(isfinite(s) for s in scores):
        raise ValueError("Invalid reranker scores")
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    expected = next(i for i, p in enumerate(case.passages) if p.id == case.expected_best_id)
    rank = order.index(expected) + 1
    decoys = [score for i, score in enumerate(scores) if i != expected]
    margin = scores[expected] - max(decoys)
    return {
        "query": query,
        "ranking": [
            {"rank": rank, **case.passages[i].model_dump(), "score": scores[i]}
            for rank, i in enumerate(order, 1)
        ],
        "expected_best_rank": rank,
        "mrr": 1 / rank,
        "top_1_correct": rank == 1,
        "procedure_strictly_beats_all_decoys": margin > 0,
        "procedure_margin_over_best_decoy": margin,
        "scoring_ms": elapsed,
    }


def run_case(settings: Settings, dataset_path: Path, output: Path) -> dict:
    raw = dataset_path.read_bytes()
    case = RerankerCase.model_validate_json(raw)
    report = {
        "case": case.model_dump(),
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "created_at": datetime.now(UTC).isoformat(),
        "versions": {name: version(name) for name in ("fastembed", "onnxruntime", "tokenizers")},
        "runtime": {"provider": "CPUExecutionProvider", "threads": 4},
        "input_policy": "Raw passage texts; no document-heading prefixes or query rewriting.",
        "score_policy": "Raw model scores; higher ranks first. Scores are not probabilities "
        "and are not calibrated across models. Input order breaks ties; "
        "strict superiority is reported separately.",
        "runs": [],
    }
    for model in case.models:
        reranker = CrossEncoder(settings.model_copy(update={"reranker_model": model}))
        for query in case.queries:
            try:
                row = {"model": model, **score_case(case, query, reranker)}
            except Exception as exc:
                row = {"model": model, "query": query, "error_type": type(exc).__name__}
            report["runs"].append(row)
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix(output.suffix + ".tmp")
            temporary.write_text(json.dumps(report, indent=2) + "\n")
            temporary.replace(output)
    return report
