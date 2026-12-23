# AI Security Knowledge Assistant

A local retrieval-augmented generation (RAG) assistant for questions about LLM
application security. It searches the **OWASP Top 10 for LLM Applications (2026)**
and uses a local language model to answer with references to the retrieved sources.

Built with **Python, FastAPI, PostgreSQL, Qdrant, and Ollama**, the assistant
combines semantic and keyword retrieval with source-backed local generation.
Evaluation tools measure retrieval quality, answer correctness, and abstention.

## Features

- Downloads and validates ten official OWASP Markdown documents.
- Splits documents into small searchable chunks linked to larger context sections.
- Combines dense semantic search with BM25 keyword search and reciprocal rank fusion.
- Reranks candidates with a cross-encoder before selecting answer context.
- Generates local Qwen answers with inline citations and source metadata.
- Returns an insufficient-evidence response when the context cannot support an answer.
- Provides reproducible retrieval and answer evaluation, including failure reporting.

The ingestion pipeline, search API, answer generation, and evaluation tools are
implemented. Fine-tuning and confidence calibration are planned; no trained adapters
are included. This is an experimental assistant: valid citation labels do not by
themselves establish that an answer is correct or supported.

## Architecture

```mermaid
flowchart TD
    docs[OWASP Markdown documents] --> chunk[Markdown-aware parent–child chunking]
    chunk --> pg[(PostgreSQL: parent text and ingestion state)]
    chunk --> encode[Dense and BM25 encoding]
    encode --> qdrant[(Qdrant: child text, vectors and metadata)]
    question[User question] --> search[Dense + BM25 search]
    qdrant --> search
    search --> fusion[Reciprocal rank fusion]
    fusion --> rerank[Cross-encoder reranking]
    rerank --> context[Expand top children into bounded parent context]
    pg --> context
    context --> llm[Local Qwen through Ollama and LangChain]
    llm --> answer[Answer with citations or insufficient evidence]
```

**Ingestion:** Original source bytes and hashes are preserved. Markdown headings
and token budgets define parent and child chunks. Parents are written to PostgreSQL
before children are indexed in Qdrant; completion is recorded after storage checks.
Unchanged inputs produce deterministic IDs, allowing retries without duplicate points.

**Retrieval:** Dense and BM25 search each retrieve up to 20 children. RRF retains
up to 20 candidates for reranking, and the top three children identify the parent
sections used for answering. Exact document and identifier filters are available.

**Generation:** Matching parents are fetched in one batch, checked against source
revisions, and fitted into the model's context budget. Matching child text provides
fallback context when a parent is missing, mismatched, or too large. The generator
returns structured answers; inline labels such as `[S1]` map to source metadata.

## Stack

| Component | Implementation |
| --- | --- |
| API and validation | FastAPI, Pydantic |
| Dense embeddings | CPU FastEmbed, `BAAI/bge-small-en-v1.5` |
| Lexical search | FastEmbed `Qdrant/bm25`, Qdrant IDF |
| Search storage | Qdrant with dense and sparse vectors |
| Parent text and ingestion state | PostgreSQL, SQLAlchemy Core, Psycopg |
| Database migrations | Alembic |
| Reranker | FastEmbed `Xenova/ms-marco-MiniLM-L-6-v2` |
| Local generation | Ollama, Qwen, LangChain |
| Development | Python 3.12+, uv, pytest, Ruff |

Application and domain code live in `core/`. Database, model, and framework
integrations live in `infrastructure/`, behind application interfaces. This keeps
retrieval and answer orchestration independent of the serving backend.

## Run locally

### Prerequisites

- Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).
- Docker with Docker Compose.
- Internet access for the initial source and model downloads.
- Enough memory for your chosen local Qwen model. Embeddings and reranking run on CPU;
  generation speed depends on the Ollama hardware configuration.

Run the following commands from the repository root.

### 1. Clone and configure

```sh
git clone https://github.com/Nikoo-Asadnejad/Security-Knowledge-Assistant.git
cd Security-Knowledge-Assistant
uv sync
cp .env.example .env
```

Edit `.env` and set a PostgreSQL password and its matching connection URL:

```dotenv
POSTGRES_PASSWORD=your_local_password
DATABASE_URL=postgresql://security_rag:your_local_password@localhost:5432/security_rag
```

URL-encode special characters in the connection URL's password. Keep `.env` out of
Git. Other settings and defaults are listed in [.env.example](.env.example).

### 2. Start storage and ingest the corpus

```sh
docker compose up -d --wait postgres qdrant
curl --fail http://localhost:6333/readyz
uv run security-rag migrate
uv run security-rag download
uv run security-rag ingest
uv run security-rag stats
```

The first ingestion may download embedding, tokenizer, and reranker artifacts as
needed by the corresponding operations. Downloaded documents and model caches are
ignored by Git. Run ingestion while serving and evaluation are stopped.

PostgreSQL and Qdrant bind to localhost and use persistent Docker volumes.
The [Qdrant dashboard](http://localhost:6333/dashboard) is available on port 6333.

### 3. Configure local generation

Use an existing Ollama server on `http://localhost:11434`, or start the optional
Compose service:

```sh
docker compose --profile llm up -d ollama
docker compose exec ollama ollama pull qwen2.5:3b
docker compose exec ollama ollama list
```

The pull explicitly downloads an example model used in this project's evaluation;
the application does not pull an LLM automatically. If you already have an Ollama
server, use it rather than starting another on the same port. With native Ollama,
use `ollama pull qwen2.5:3b` instead of `docker compose exec`.

Set the exact installed model tag in `.env`:

```dotenv
LLM_BASE_URL=http://localhost:11434
LLM_MODEL=qwen2.5:3b
LLM_CONTEXT_WINDOW=4096
LLM_MAX_OUTPUT_TOKENS=512
LLM_TIMEOUT_SECONDS=120
```

No LLM API key is required. Search can run without Ollama; answers require it.
The optional container does not configure GPU passthrough; use an appropriately
configured Ollama installation if you need hardware acceleration.

### 4. Start the API

```sh
uv run uvicorn security_rag.api:app --host 127.0.0.1 --port 8000
```

Open [interactive API documentation](http://127.0.0.1:8000/docs), or send a request
from another terminal:

```sh
curl -fsS http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How can prompt injection be mitigated?","identifier":"LLM01"}'
```

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Health endpoint |
| `POST /search` | Retrieve ranked chunks using `query` |
| `POST /ask` | Generate a grounded answer using `question` |

Both POST endpoints accept optional `document_id` and `identifier` filters.
`/ask` returns the answer, status, cited source metadata, retrieval mode, degradation
flag, and estimated input-token count. Dependency and invalid-generation failures
are reported separately from insufficient evidence.

To stop services while preserving stored data:

```sh
docker compose --profile llm down
```

## Evaluation and development

```sh
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

Default tests use mocks and local fixtures; optional live database/tokenizer tests
require explicit configuration. Downloaded corpus cases may be skipped when their
inputs are unavailable. See the [evaluation guide](evaluation/README.md) for
benchmark methodology and the [implementation plan](specs/implementation-plan.md)
for storage and failure-handling requirements.

With the corpus indexed, run retrieval evaluation or include local generation:

```sh
uv run security-rag evaluate --validate-only
uv run security-rag evaluate --output evaluation/results/retrieval-all.json
uv run security-rag evaluate --answers --output evaluation/results/answers-all.json
```

Reports include Recall@3, Precision@3, Hit Rate@3, MRR@3, nDCG@3, exact-code hits,
and stage timings. Answer correctness and semantic citation support require review.

On the archived 20-question development benchmark, hybrid RRF
scored 0.6966 nDCG@3, compared with 0.6029 after the configured MiniLM reranker.
These scores average 16 answerable questions. Offline comparisons also tested
reranker input formats, model sizes, and rank fusion. The historical answer run
exposed generation failures and incorrect answers despite valid citation labels.
These small experiments motivate further evaluation; they do not establish
production accuracy or a universal ranking of retrieval methods.

Read the [retrieval results](evaluation/retrieval-report.md) and
[answer evaluation and limitations](evaluation/README.md) for exact configurations,
review methods, and denominators.

## Roadmap

- Use the selected `Qwen/Qwen3-4B` checkpoint. Generate source-grounded Q&A with
  the assistant after assigning fact groups to separate train, validation,
  calibration and test splits (approximately 70/10/10/10).
- Fine-tune evidence-based answering with separate LoRA and QLoRA experiments,
  covering evidence sufficiency, grounded answers, citations, abstention, and distractors.
- Preserve the evidence-tuned checkpoints, then continue domain-knowledge training
  on copies using source-reviewed OWASP question–answer examples.
- Compare the base model and tuned models with and without retrieval; measure
  correctness, evidence support, confidence calibration, abstention, latency, and memory.
- Design document updates and coordinated lifecycle handling across both stores.

Fine-tuning and confidence diagnostics are planned. See the
[implementation roadmap](specs/implementation-plan.md) and
[fine-tuning experiment plan](specs/fine-tuning-experiment-plan.md) for details.

Current limitations include conservative prompt-token estimates, a small development
benchmark, and initial-ingestion-only lifecycle support. Changing indexed documents
or chunking/sparse configuration is rejected until the update workflow is implemented.
Refreshing downloaded files alone does not update the index.

## Project structure

| Path | Contents |
| --- | --- |
| [`src/security_rag/core/`](src/security_rag/core/) | Domain models, use cases, and application interfaces |
| [`src/security_rag/infrastructure/`](src/security_rag/infrastructure/) | Storage, embeddings, chunking, and generation adapters |
| [`src/security_rag/api.py`](src/security_rag/api.py) | FastAPI endpoints |
| [`src/security_rag/cli.py`](src/security_rag/cli.py) | Download, migration, ingestion, and evaluation commands |
| [`tests/`](tests/) | Unit tests and optional integration checks |
| [`evaluation/`](evaluation/) | Datasets, review guidance, and archived reports |
| [`specs/`](specs/) | Architecture and experiment plans |

## OWASP attribution

The corpus comes from the OWASP GenAI Security Project / OWASP Foundation's
[OWASP Top 10 for LLM Applications, 2026](https://github.com/GenAI-Security-Project/GenAI-LLM-Top10/tree/main/2026/final).
The source documents are licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The downloader preserves the original Markdown. Retain attribution and license
links when sharing the material; identify changes and follow ShareAlike terms for
adapted OWASP content. This project is an independent implementation using that corpus.
