"""Versioned section-level relevance labels, validated against original source bytes."""

import hashlib
import json
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from security_rag.core.domain.chunks import ChildChunk
from security_rag.core.domain.manifest import DOCUMENT_FILES


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file_name: str
    heading_path: tuple[str, ...] = Field(min_length=1)
    quote: str = Field(min_length=1)
    grade: int = Field(default=1, ge=1, le=2, strict=True)

    def matches(self, child: ChildChunk) -> bool:
        return (
            child.file_name == self.file_name
            and child.heading_path[1 : 1 + len(self.heading_path)] == self.heading_path
        )


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    category: Literal["semantic", "exact_code", "keyword", "insufficient_evidence"]
    question: str = Field(min_length=1)
    evidence: list[Evidence]
    expected_facts: list[str] = Field(min_length=1)
    exact_code: str | None = None

    @model_validator(mode="after")
    def validate_labels(self) -> Self:
        if bool(self.evidence) == (self.category == "insufficient_evidence"):
            raise ValueError("Only insufficient-evidence questions have no relevance labels")
        if (self.category == "exact_code") != bool(self.exact_code):
            raise ValueError("Exact-code questions require an exact code")
        keys = [(e.file_name, e.heading_path) for e in self.evidence]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate relevance labels")
        return self


class Dataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str
    source_hashes: dict[str, str]
    questions: list[Question] = Field(min_length=20, max_length=20)

    @model_validator(mode="after")
    def validate_questions(self) -> Self:
        if len({q.id for q in self.questions}) != len(self.questions):
            raise ValueError("Duplicate question IDs")
        if {q.category for q in self.questions} != {
            "semantic",
            "exact_code",
            "keyword",
            "insufficient_evidence",
        }:
            raise ValueError("Dataset must cover all four categories")
        return self


def load_dataset(path: Path, data_dir: Path) -> Dataset:
    dataset = Dataset.model_validate_json(path.read_text())
    if set(dataset.source_hashes) != set(DOCUMENT_FILES):
        raise ValueError("Dataset must pin all ten OWASP documents")
    for name, expected in dataset.source_hashes.items():
        raw = (data_dir / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Source changed: {name}; review labels before evaluation")
    for question in dataset.questions:
        for evidence in question.evidence:
            if evidence.file_name not in dataset.source_hashes:
                raise ValueError("Evidence refers to an unknown document")
            text = (data_dir / evidence.file_name).read_text()
            # Resolve exact relative heading paths, excluding the document-title heading.
            path_parts: list[tuple[int, str]] = []
            found = False
            content: list[str] = []
            for line in text.splitlines():
                if line.startswith("#") and " " in line:
                    hashes, title = line.split(" ", 1)
                    if hashes.strip("#") == "":
                        level = len(hashes)
                        path_parts = [(n, t) for n, t in path_parts if n < level]
                        path_parts.append((level, title.strip()))
                active = tuple(t for n, t in path_parts if n > 2)
                if active[: len(evidence.heading_path)] == evidence.heading_path:
                    content.append(line)
                    found = True
            if not found or evidence.quote not in "\n".join(content):
                raise ValueError(f"Evidence cannot be resolved: {question.id}")
    return dataset


def dataset_hash(dataset: Dataset) -> str:
    data = dataset.model_dump()
    for row, question in zip(data["questions"], dataset.questions, strict=True):
        for label, evidence in zip(row["evidence"], question.evidence, strict=True):
            if "grade" not in evidence.model_fields_set:
                # Preserve the digest of historical datasets without explicit grades.
                del label["grade"]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
