import json
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from qdrant_client import QdrantClient
from test_ingestion import index_entries

from security_rag.core.application.ports import Candidate, SearchFilters
from security_rag.core.domain.lexical import lexical_text
from security_rag.core.domain.revisions import document_revision
from security_rag.core.domain.vectors import SparseVector
from security_rag.evaluation.dataset import Dataset, Evidence, Question, dataset_hash, load_dataset
from security_rag.evaluation.runner import evaluate, retrieval_metrics
from security_rag.infrastructure.markdown_chunker import MarkdownChunker
from security_rag.infrastructure.persistence.qdrant import QdrantStore


def question(child, **overrides):
    return Question.model_validate(
        {
            "id": "q1",
            "category": "exact_code",
            "question": "LLM01 controls?",
            "exact_code": "LLM01",
            "expected_facts": ["Use controls"],
            "evidence": [
                {
                    "file_name": child.file_name,
                    "heading_path": list(child.heading_path[1:]),
                    "quote": "Use controls",
                }
            ],
            **overrides,
        }
    )


def test_metrics_count_sections_once_and_observe_rank(tokenizer, make_document):
    chunks = MarkdownChunker(tokenizer).chunk(
        make_document("### Controls\nUse controls.\n\n### Other\nOther text.\n")
    )
    relevant, other = (Candidate(c, 1.0) for c in chunks.children)
    q = question(relevant.child)
    metrics = retrieval_metrics(q, [relevant, relevant, other], [other, relevant, relevant])
    assert metrics == {
        "candidate_recall": 1,
        "recall_at_3": 1,
        "precision_at_3": 1 / 3,
        "hit_rate_at_3": 1,
        "mrr_at_3": 0.5,
        "ndcg_at_3": pytest.approx(0.6309297535714575),
        "exact_code_hit_at_3": 1,
    }
    assert retrieval_metrics(q, [relevant], [other])["recall_at_3"] == 0
    negative = question(
        relevant.child, category="insufficient_evidence", evidence=[], exact_code=None
    )
    assert all(v is None for v in retrieval_metrics(negative, [other], [other]).values())


def test_bm25_baseline_uses_sparse_vector_and_same_filters(
    tokenizer, make_document, sparse_encoder
):
    chunks = MarkdownChunker(tokenizer).chunk(
        make_document("### Controls\nUnique sandbox.\n\n### Other\nOther text.\n")
    )
    entries = index_entries(chunks)
    with closing(QdrantClient(":memory:")) as client:
        store = QdrantStore(client, "evaluation")
        store.ensure_collection()
        store.upsert(
            entries,
            [[1.0] + [0.0] * 383] * len(entries),
            sparse_encoder.encode([lexical_text(e.child) for e in entries]),
            sparse_encoder.config.fingerprint,
        )
        index = store.search_index(
            [document_revision(chunks)], sparse_encoder.config.fingerprint, len(entries)
        )
        sparse = sparse_encoder.encode(["sandbox"], query=True)[0]
        hits = index.candidates([], sparse, SearchFilters(), limit=20, mode="bm25")
        assert [h.child.id for h in hits] == [chunks.children[0].id]
        assert not index.candidates(
            [], sparse, SearchFilters(identifier="CWE-79"), limit=20, mode="bm25"
        )
        assert not index.candidates([], None, SearchFilters(), limit=20, mode="bm25")


def test_runner_preserves_rrf_pool_and_records_failures(tokenizer, make_document):
    chunks = MarkdownChunker(tokenizer).chunk(
        make_document("### Controls\nUse controls.\n\n### Other\nOther text.\n")
    )
    q = question(chunks.children[0])
    raw = json.loads(Path("evaluation/questions.json").read_text())
    dataset = Dataset.model_validate(raw)
    # Use valid dataset shape while keeping this test independent of source files and services.
    dataset = dataset.model_copy(update={"questions": [q]})
    relevant, other = (Candidate(c, 1.0) for c in chunks.children)
    encoder, index, reranker, ask = (MagicMock() for _ in range(4))
    encoder.encode_query.return_value = ([1.0], SparseVector([1], [1.0]))
    index.candidates.return_value = [other, relevant]
    reranker.score.return_value = [0.0, 1.0]
    ask.side_effect = RuntimeError("credential must never appear in report")
    snapshots = []
    report = evaluate(
        dataset, encoder, index, reranker, ask=ask, save=lambda r: snapshots.append(json.dumps(r))
    )
    modes = report["rows"][0]["retrieval"]
    assert modes["hybrid"]["metrics"]["mrr_at_3"] == 0.5
    assert modes["hybrid_reranked"]["metrics"]["mrr_at_3"] == 1
    assert modes["hybrid"]["candidate_ids"] == modes["hybrid_reranked"]["candidate_ids"]
    assert report["summary"]["ask"]["errors"] == 1
    assert report["summary"]["ask"]["answerable_response_rate"] == 0
    assert report["summary"]["ask"]["status_agreement_all_requests"] == 0
    assert "credential" not in snapshots[0]
    reranker.score.return_value = [float("nan"), 1.0]
    failed = evaluate(dataset, encoder, index, reranker)
    assert failed["rows"][0]["retrieval_error_type"] == "ValueError"
    assert "hybrid_reranked" not in failed["rows"][0]["retrieval"]


def test_dataset_rejects_stale_sources_and_invalid_labels(tmp_path):
    path = Path("evaluation/questions.json")
    dataset = Dataset.model_validate_json(path.read_text())
    for name in dataset.source_hashes:
        (tmp_path / name).write_text("changed")
    with pytest.raises(ValueError, match="Source changed"):
        load_dataset(path, tmp_path)
    with pytest.raises(ValueError, match="Duplicate question"):
        Dataset.model_validate(
            {**dataset.model_dump(), "questions": [dataset.questions[0].model_dump()] * 20}
        )


def test_labeled_local_corpus_if_present():
    if not Path("data/owasp/LLM01_PromptInjection.md").is_file():
        pytest.skip("Downloaded OWASP corpus is optional")
    assert len(load_dataset(Path("evaluation/questions.json"), Path("data/owasp")).questions) == 20


@pytest.mark.parametrize("grade", [0, 3, -1, True, "2", 1.5])
def test_evidence_rejects_invalid_grades(grade):
    with pytest.raises(ValueError, match="grade"):
        Evidence(file_name="file.md", heading_path=("Controls",), quote="Use controls", grade=grade)


def test_dataset_hash_keeps_legacy_labels_and_includes_explicit_grades():
    import hashlib

    raw = json.loads(Path("evaluation/questions.json").read_text())
    for row in raw["questions"]:
        for label in row["evidence"]:
            label.pop("grade", None)
    legacy_hash = hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()
    legacy = Dataset.model_validate(raw)
    assert legacy.questions[0].evidence[0].grade == 1
    assert dataset_hash(legacy) == legacy_hash
    raw["questions"][0]["evidence"][0]["grade"] = 2
    assert dataset_hash(Dataset.model_validate(raw)) != legacy_hash


def test_evaluate_cli_validates_without_loading_models(monkeypatch, capsys):
    import sys
    from unittest.mock import patch

    from security_rag.cli import main

    monkeypatch.setattr(sys, "argv", ["security-rag", "evaluate", "--validate-only"])
    with patch("security_rag.evaluation.dataset.load_dataset") as load:
        load.return_value.questions = [None] * 20
        main()
    assert json.loads(capsys.readouterr().out) == {"valid": True, "questions": 20}
