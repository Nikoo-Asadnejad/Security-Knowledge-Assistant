"""Read-only composition for evaluation against the completed local corpus."""

import json
from contextlib import closing
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from qdrant_client import QdrantClient

from security_rag.bootstrap import _chunker
from security_rag.config import Settings
from security_rag.core.application.answer import AnswerGenerator, Ask, GeneratedAnswer
from security_rag.core.application.search import Search, completed_corpus
from security_rag.core.domain.manifest import VERSION
from security_rag.evaluation.dataset import load_dataset
from security_rag.evaluation.runner import evaluate
from security_rag.infrastructure.embeddings.fastembed.bm25 import config_for_average
from security_rag.infrastructure.embeddings.fastembed.embedder import Embedder
from security_rag.infrastructure.embeddings.fastembed.reranker import CrossEncoder
from security_rag.infrastructure.embeddings.fastembed.search_encoder import SearchEncoder
from security_rag.infrastructure.generation.answer_generator import LangChainGenerator
from security_rag.infrastructure.generation.model_factory import create_local_chat_model
from security_rag.infrastructure.persistence.postgres.postgres_store import PostgresStore
from security_rag.infrastructure.persistence.qdrant import QdrantStore


class RecordedGenerator:
    """Retain the exact bounded context for semantic citation review."""

    def __init__(self, generator: AnswerGenerator) -> None:
        self.generator = generator
        self.context = ""

    def estimate_input_tokens(self, question: str, context: str) -> int:
        return self.generator.estimate_input_tokens(question, context)

    def generate(self, question: str, context: str) -> GeneratedAnswer:
        self.context = context
        return self.generator.generate(question, context)


def run_evaluation(settings: Settings, dataset_path: Path, output: Path, *, answers: bool) -> dict:
    dataset = load_dataset(dataset_path, settings.data_dir)
    started = perf_counter()
    chunker = _chunker(settings)
    with (
        closing(PostgresStore.from_settings(settings)) as parents,
        closing(QdrantClient(url=str(settings.qdrant_url), timeout=30)) as client,
        parents.search_snapshot() as (config, states),
    ):
        if config is None or config != config_for_average(
            config.avg_len,
            k=settings.bm25_k,
            b=settings.bm25_b,
            token_max_length=settings.bm25_token_max_length,
        ):
            raise ValueError("Missing or incompatible sparse configuration; ingest first")
        revisions, count = completed_corpus(states, config.fingerprint, chunker.config_hash)
        hashes_by_code = {
            name.partition("_")[0].lower(): value for name, value in dataset.source_hashes.items()
        }
        if any(
            hashes_by_code[
                revision.document_id.removeprefix(f"owasp-llm-{VERSION}-").partition("-")[0]
            ]
            != revision.document_hash
            for revision in revisions
        ):
            raise ValueError("Indexed corpus differs from labeled source revision")
        index = QdrantStore(client, settings.qdrant_collection).search_index(
            revisions, config.fingerprint, count
        )
        encoder = SearchEncoder(Embedder(settings, chunker.tokenizer), settings).for_config(config)
        reranker = CrossEncoder(settings)
        search = Search(encoder, index, reranker)
        generator = RecordedGenerator(
            LangChainGenerator(settings, partial(create_local_chat_model, settings=settings))
        )
        ask = (
            Ask(
                search.retrieve,
                parents.get_parents,
                generator,
                context_window=settings.llm_context_window,
                max_output_tokens=settings.llm_max_output_tokens,
            )
            if answers
            else None
        )
        metadata = {
            "created_at": datetime.now(UTC).isoformat(),
            "setup_ms": (perf_counter() - started) * 1000,
            "embedding_model": settings.embedding_model,
            "reranker_model": settings.reranker_model,
            "llm_model": settings.llm_model if answers else None,
            "llm_context_window": settings.llm_context_window,
            "llm_max_output_tokens": settings.llm_max_output_tokens,
            "chunking_hash": chunker.config_hash,
            "sparse_hash": config.fingerprint,
            "indexed_children": count,
            "versions": {
                name: version(name)
                for name in ("security-rag", "qdrant-client", "fastembed", "langchain-ollama")
            },
        }

        def save(report: dict) -> None:
            report["environment"] = metadata
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix(output.suffix + ".tmp")
            temporary.write_text(json.dumps(report, indent=2) + "\n")
            temporary.replace(output)

        def run_ask(question, filters):
            generator.context = ""
            return ask.run(question, filters)

        return evaluate(
            dataset,
            encoder,
            index,
            reranker,
            ask=run_ask if ask else None,
            answer_context=lambda: generator.context,
            save=save,
        )
