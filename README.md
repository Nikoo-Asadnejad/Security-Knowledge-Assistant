# AI Security Knowledge Assistant

A local RAG assistant that answers LLM security questions using retrieved OWASP
documentation, dense + BM25 hybrid retrieval, and local Qwen through Ollama in Docker
and LangChain. It uses local CPU embeddings, PostgreSQL for parents, and Qdrant for searchable
children.
Built with Python 3.12+, uv, and FastAPI.

## Status

Phases 1–4 are implemented: document downloading, Markdown-aware parent–child
chunking, persistent PostgreSQL parents and ingestion state, local CPU embeddings,
and initial Qdrant child indexing with both dense and BM25 sparse vectors.
Phase 5 implements hybrid retrieval and `/search`. Document updates are deferred
to Phase 8; its flow will be discussed before implementation.
Phase 6 adds `/ask`, bounded parent context, and source citations using a replaceable
generation adapter. Automated tests use mocked generation endpoints. Local generation
and citation validation were also smoke-tested with `qwen2.5:3b` in Docker using an
isolated retrieval fixture. Phase 7 now includes a completed 20-question corpus
benchmark and an isolated API-key reranker check. The benchmark exposed generation
failures and reranking regressions; see [Evaluation results](#evaluation-results).
Reranker enhancements are planned as Phase 7.1 and have not changed production ranking.

The implementation plan is in [specs/implementation-plan.md](specs/implementation-plan.md).

## Code layout

| Package | Responsibility |
| --- | --- |
| `core/application/` | Ingestion, retrieval, answer orchestration, context budgeting, revision policies, and their interfaces. |
| `core/domain/` | Document, chunk, revision, and vector models plus Markdown and lexical rules. |
| `infrastructure/persistence/` | PostgreSQL and Qdrant implementations of the storage ports. |
| `infrastructure/embeddings/` | FastEmbed dense and sparse encoders and their tokenizer. |
| `infrastructure/generation/` | LangChain prompt/model/output pipeline, ChatOllama, and local token estimates. |
| `infrastructure/` | Markdown chunking, local document loading, and HTTP downloading. |
| `bootstrap.py` | Wires concrete adapters into the CLI workflows and manages resource lifetimes. |
| `cli.py` | Parses arguments, prints results, and sets exit codes. |

The core contains the application and domain layers. The application depends on
the domain, and concrete adapters live in infrastructure. The application checks
revision eligibility inside the PostgreSQL transaction that writes parents and
processing state.

## Pipeline flow

### Ingestion

The offline pipeline processes one document at a time. Every child batch receives
both dense and BM25 vectors before storage. Parents are persisted before child writes.

```mermaid
flowchart TD
    source["Ten allowlisted OWASP Markdown files"] --> download["Download and validate<br/>Preserve original files and source hashes"]
    download --> chunk["Markdown-aware parent–child chunking<br/>Headings, token budgets, deterministic IDs"]
    chunk --> parents[("PostgreSQL<br/>Persist parents and processing state")]
    parents --> batch["Validate persisted parent references<br/>Prepare child inputs in bounded batches"]
    batch --> dense["FastEmbed dense vectors<br/>BAAI/bge-small-en-v1.5"]
    batch --> sparse["BM25 sparse vectors<br/>Shared lexical preprocessing"]
    dense --> points[("Qdrant: one child collection<br/>Dense + BM25 vectors, child text,<br/>parent IDs and source metadata")]
    sparse --> points
    points --> verify["Verify both vectors, payloads<br/>and parent references"]
    verify --> complete[("PostgreSQL<br/>Mark revision completed")]

```

Parents supply answer context; only children receive embeddings. PostgreSQL parent
writes precede Qdrant child writes, and incomplete ingestion remains retryable.

### Retrieval and answers

Phase 5 implements hybrid retrieval and `/search`. Phase 6 adds parent
expansion and `/ask`. The cross-encoder reranks the fused candidates before either
response path.

```mermaid
flowchart TD
    question["User question"] --> dense["Dense query embedding<br/>Same model as ingestion"]
    question --> sparse["BM25 query encoding<br/>Same lexical preprocessing as ingestion"]
    dense --> semantic["Qdrant dense search<br/>Up to 20 child hits"]
    sparse --> lexical["Qdrant BM25 search with IDF<br/>Up to 20 child hits"]
    filters["Optional document or explicit<br/>exact-identifier filter"] -.-> semantic
    filters -.-> lexical
    semantic --> fusion["Reciprocal rank fusion<br/>Up to 20 unique child candidates"]
    lexical --> fusion
    fusion --> rerank["Cross-encoder reranking<br/>ms-marco-MiniLM-L6-v2"]
    rerank --> top["Top 3 children"]
    top --> search["/search<br/>Child text, scores and source metadata"]
    top --> deduplicate["/ask: deduplicate parent IDs<br/>Preserve retrieval rank"]
    deduplicate --> parents[("PostgreSQL<br/>One batch lookup of matching parents")]
    parents --> validate["Validate parent IDs and revision hashes<br/>Use child text for missing or mismatched parents"]
    validate --> context["Build context within the LLM token budget"]
    context --> llm["LangChain + local Qwen<br/>Ollama in Docker"]
    llm --> answer["Answer with citations<br/>Only sources included in context"]
```

## Development setup

Install Python 3.12+ and uv, then run:

```sh
uv sync
cp .env.example .env
uv run security-rag --help
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Run commands from the project root. Settings load from `.env`; environment variables
take precedence. Keep secrets in `.env`. Local Ollama requires no LLM API key.

The settings in `.env.example` configure the download directory, per-request timeout,
retry count, Qdrant URL and collection, embedding model, and local generation endpoints.
`DOWNLOAD_RETRIES` is the number of retries after the initial attempt (default 2,
maximum 5). `DOWNLOAD_TIMEOUT_SECONDS` must be positive (default 30).

## Local PostgreSQL and Qdrant

After copying `.env.example` to `.env`, set `POSTGRES_PASSWORD` to a local password
and set `DATABASE_URL` to `postgresql://security_rag:<password>@localhost:5432/security_rag`.
URL-encode special characters in the URL password. A generated hexadecimal password
avoids that encoding step. Keep both values in the ignored `.env`, out of Git.
`POSTGRES_USER` and `POSTGRES_DB` default to `security_rag`; keep the URL consistent
if you change them. PostgreSQL initialization settings apply when its volume is first created.

Start Docker, then run from the project root:

```sh
docker compose up -d --wait
curl --fail http://localhost:6333/readyz
uv run security-rag migrate
```

Compose uses PostgreSQL 17 and Qdrant 1.19.2. Both ports bind only to localhost
(PostgreSQL 5432, Qdrant HTTP 6333); both stores use persistent named volumes.
PostgreSQL has a readiness health check. The Qdrant dashboard is available at
[localhost:6333/dashboard](http://localhost:6333/dashboard).

`migrate` explicitly applies Alembic's versioned Python migrations in
`src/security_rag/infrastructure/persistence/postgres/migrations/versions/` transactionally and records the
current revision in `alembic_version`. Repeating it is safe. Keep applied revisions
unchanged and add a new revision for subsequent schema changes. Migration definitions
are frozen separately from the application's current SQLAlchemy table definitions.
An existing database with the original `001_parent_storage.sql` checksum is adopted
without recreating tables or changing parent data; its historical `schema_migrations`
table is retained. Unknown or modified legacy migrations are rejected.
Importing the application and running other commands never migrate the schema.
PostgreSQL access uses SQLAlchemy Core expressions with the Psycopg 3 driver;
application queries and migrations contain no handwritten SQL. Pydantic chunk models
remain independent of persistence definitions. Each store owns a SQLAlchemy engine
with a pool bounded by `DATABASE_POOL_SIZE` (default 4, maximum 16), no overflow
connections, and connection health checks. `DATABASE_TIMEOUT_SECONDS` sets the pool
acquisition, connection establishment, and statement timeouts. Budget connections
across every worker and replica; each process has its own pool. Write operations use
explicit transactions, with connections released before embedding or Qdrant calls.

```sh
docker compose down
```

Stopping services preserves their named volumes. Downloading and previewing chunks
require neither database.

## Ingest documents

With PostgreSQL and Qdrant running:

```sh
uv run security-rag migrate
uv run security-rag download
uv run security-rag ingest
uv run security-rag stats
```

`ingest` is an explicit offline command; starting containers does not ingest data.
Run ingestion offline. PostgreSQL grants one writer lock per database for the
whole command. A second ingestion exits with an error, and search returns 503
while the writer holds the lock. The initial pipeline is:

1. Load and validate each local Markdown document.
2. Build bounded parents and children with deterministic IDs and revision hashes.
3. Persist parents and `processing` state in PostgreSQL.
4. Validate parent references for a bounded batch of children.
5. Generate dense vectors and BM25 sparse vectors for that same batch.
6. Write both representations and child metadata together in one Qdrant upsert.
7. Validate stored parents, payloads, and both vector representations, then mark the document complete.

Dense encoding uses CPU FastEmbed `BAAI/bge-small-en-v1.5`, initialized only when
needed and reused within the process. Its output has 384 dimensions; complete child
inputs are checked against the matching tokenizer without silent truncation. Chunking and dense
embedding share `CHILD_MAX_TOKENS` (default 450, maximum 512). Keep the same
budget for an already indexed corpus, since changing it changes the chunking
fingerprint and requires the Phase 8 update flow.

BM25 encoding uses local FastEmbed `Qdrant/bm25`, with Qdrant applying IDF once.
The first ingestion measures average analyzed child length and freezes it in
PostgreSQL's `sparse_configuration`. It is reused on subsequent runs. Defaults are
`BM25_K=1.2`, `BM25_B=0.75`, and `BM25_TOKEN_MAX_LENGTH=512`. Model artifacts are
cached in the ignored `EMBEDDING_CACHE_DIR` (default `data/models`).

The pipeline always encodes and writes both vectors. It has no per-point sparse
existence check, dense-only write mode, sparse repair, or backfill command. Repeating
an unchanged input regenerates both vectors and upserts the same deterministic IDs,
so it does not create duplicate points. It retains `processing` state on a failed
write; a repeated run of that same input executes the complete dual-vector path.

Parents remain in PostgreSQL. Each Qdrant point contains the unnamed dense vector,
the named `bm25` sparse vector, child text, `parent_id`, source/revision metadata,
canonical `identifiers`, and `sparse_config_hash`. Parent text is not copied into
child payloads. A new collection defines both vector spaces from creation. Existing
collections must already have the expected dense and sparse schema; ingestion does
not migrate dense-only collections.

Lexical input combines the document code, unique title/heading path, and rendered
child body. Shared preprocessing lowercases input, disables stemming and stopwords,
preserves digits, and adds stable alphanumeric aliases for recognized punctuated
codes. Supported patterns include `LLM01`, `CWE-79`, `CVE-2026-12345`,
`ERR_CONNECTION_RESET`, and `0x80070005`. Exact identifier equality uses the
`identifiers` keyword index; BM25 supplies relevance ranking. `document_id` also
has a keyword index. Tokens longer than the configured character limit fail
explicitly instead of being silently dropped.

The sparse configuration hash includes the model/library version, analyzer/input
format, token limit, BM25 parameters, and frozen average. Changing a stored document,
its chunking configuration, or the frozen sparse configuration is currently rejected.
Replacement, obsolete-record removal, incremental skips, and repair are deferred to
Phase 8. We will discuss their flow before implementing it. Existing parent and
vector records are not deleted by this initial-ingestion command.

The command processes one document at a time with bounded batches
(`INGESTION_BATCH_SIZE`, default 32, maximum 256). JSON output reports processed and
failed document counts, parent/child counts, token ranges, dense/sparse encoding
durations, sparse nonzero terms/configuration, and persistence/indexing durations.
It exits nonzero if any document fails. PostgreSQL and Qdrant have no shared transaction;
completion is recorded only after stored records have been verified.

`stats` reads persisted state, the frozen sparse configuration, and collection counts
without loading models. The application’s `resolve_parents()` uses one batched
parent-store lookup and excludes missing or mismatched revisions. Phase 6 uses the same revision rules to
build answer context without loading the parent corpus into memory.

## Search API

After all documents have been ingested, start the API and query it:

```sh
uv run uvicorn security_rag.api:app --host 127.0.0.1 --port 8000
curl -fsS http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"How can I reduce the risks of prompt injection?","identifier":"LLM01"}'
```

`POST /search` accepts `query` and optional `document_id` and `identifier` filters.
The CPU reranker defaults to `Xenova/ms-marco-MiniLM-L-6-v2` and uses the
embedding cache. Models load on first use.

The API encodes the question for dense semantic search and BM25 lexical search,
prefetches up to 20 children from each branch, and fuses their rankings with reciprocal
rank fusion (RRF). The union can contain up to 40 children; fusion will retain at most
20 for cross-encoder reranking, and `/search` returns up to three children.
Apply the same optional document or explicit exact-identifier filter to both branches
before their candidate limits. [Qdrant's Query API supports prefetch and RRF fusion](https://qdrant.tech/documentation/search/hybrid-queries/).

Dense retrieval covers semantic paraphrases; BM25 supplies lexical evidence for
specific keywords and codes present in the indexed content or metadata. RRF combines
ranks because dense and BM25 scores have different scales. Responses distinguish
fusion scores from reranker scores. Branch scores and ranks are null when they
were not collected. Queries with no lexical terms use
`dense_only`. A nonempty sparse query uses RRF even if the sparse prefetch
finds no hits. Encoder or store failures and incomplete indexing return 503.
Reranker failure returns the first three candidates in retrieval order with
`degraded: true` and null reranker scores.

In Phase 6, `/ask` deduplicates those children's parent IDs and fetches the matching
parents from PostgreSQL in one parameterized batch query. It preserves the rank
of each parent's highest-ranked child, validates document/configuration revisions,
and builds the generation context within the LLM's token budget. A request loads
at most three parents into memory with the selected Top-3 retrieval configuration.
The application will not load the parent corpus into memory at startup.

Missing or mismatched parent records use the matching child text as fallback.
A PostgreSQL lookup failure is logged and returned as a service-unavailable
response. Answers cite only sources included in the generation context.

## Local Qwen answers

Use your existing Ollama container with port 11434 published on localhost, or
start the optional Compose service using an image already present on this machine:

```sh
docker compose --profile llm up -d --pull never ollama
docker compose exec ollama ollama list
```

The service stores Ollama data in the persistent `ollama_storage` volume. An existing
container can use its own model volume; configure the application to reach that
container rather than starting another server on the same port. This setup performs
no model pulls. Set the exact Qwen tag listed by Ollama in `.env`:

```dotenv
LLM_BASE_URL=http://localhost:11434
LLM_MODEL=<your-installed-Ollama-Qwen-tag>
LLM_CONTEXT_WINDOW=4096
LLM_MAX_OUTPUT_TOKENS=512
LLM_TIMEOUT_SECONDS=120
```

For example, `qwen2.5:3b` is an Ollama tag; a Docker Model Runner `ai/qwen...` image
identifier is not an Ollama model tag. The application runs on the host and connects
to the published port. If the API is later containerized, use `http://ollama:11434`
on the Compose network. See the [Ollama Docker instructions](https://docs.ollama.com/docker).

Ollama has no standard preflight token-count endpoint. Context budgeting therefore
uses a deliberately conservative local estimate: one token per UTF-8 byte of the
complete system/user message bodies, plus 256 tokens for the standard Qwen chat
wrapper. The output budget is reserved before context is fitted. This requires no
network calls, extra tokenizer files, or model downloads, but can include less
context than exact token counting. Revisit the allowance when changing tokenizers
or using a custom chat template. The API labels the value `estimated_input_tokens`.
`ChatOllama` sends the configured context/output limits as `num_ctx`/`num_predict`,
requests JSON output, and disables Qwen thinking for this answer pipeline.

After ingestion, run the API and ask a question:

```sh
uv run uvicorn security_rag.api:app --host 127.0.0.1 --port 8000
curl -fsS http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How can prompt injection be mitigated?","identifier":"LLM01"}'
```

`POST /ask` accepts `question` and the same optional document/identifier filters as
`/search`. It returns `answer`, `status` (`answered` or `insufficient_evidence`),
`sources`, `retrieval_mode`, `degraded`, and the complete prompt's `estimated_input_tokens`.
Inline labels such as `[S1]` map to source metadata with `citation_id`, `parent_id`,
`matched_child_ids`, document title, section, filename, GitHub URL, and `context_kind`
(`parent` or `children`). Only cited sources are returned.

Full parents are preferred. Complete matching children are used when a parent is
missing, mismatched, or does not fit; remaining context is omitted in retrieval
order. Empty context and model abstention return an explicit insufficient-evidence
response. Unknown citation labels, invented links, incomplete output, or generation
dependency failures return a sanitized 503. Citation checks establish provenance;
semantic support and answer correctness require separate evaluation; the Phase 7
baseline found semantic failures despite valid citation labels.

The `Ask` use case depends only on the `AnswerGenerator` interface's
`estimate_input_tokens` and `generate` methods. LangChain's prompt, chat model, and
structured output parser live in the infrastructure adapter. Changing a compatible
local model requires configuration only. A different backend can implement that
interface and be selected in `bootstrap.py`; it must also supply an appropriate
prompt-budget estimate. LangGraph can compose these use cases later if branching
or stateful workflows become necessary.

Within the LangChain adapter, model construction is injected through a factory
returning the generic `BaseChatModel` interface. The Ollama connection
options are isolated in `infrastructure/generation/model_factory.py`. That factory
returns `ChatOllama`, which calls the native Ollama API; the generation pipeline
has no dependency on a concrete model class. Another LangChain chat integration can
be supplied through the factory without changing the prompt/output pipeline.

Phase 7 compares dense-only, BM25-only, fused, and reranked results on the same
labeled questions, including code/keyword cases and semantic paraphrases. Reports
measure candidate recall, five Top-3 retrieval metrics, exact-code hit rate, reviewed
context quality, and stage timings. Synthetic error codes belong in isolated tests; retrieval cannot
supply error-code documentation absent from the OWASP corpus. The full defaults,
initial-ingestion acceptance criteria, and failure behavior are in the implementation plan.

## Download OWASP documents

```sh
uv run security-rag download
uv run security-rag download --refresh
```

The downloader fetches only the ten explicitly listed Markdown files from the
[canonical 2026 source directory](https://github.com/GenAI-Security-Project/GenAI-LLM-Top10/tree/main/2026/final).
It saves the original bytes under `data/owasp/` by default, without cloning the
repository or downloading an archive. Downloaded files are ignored by Git.

Existing files are validated and skipped by default. Use `--refresh` to replace
them. Requests have timeouts and bounded exponential retries for transport errors,
HTTP 408/429/5xx, and invalid response content. Other HTTP errors and redirects fail
immediately. Responses must be HTTP 200, have a Markdown/plain-text content type,
and contain nonempty UTF-8 Markdown with the expected document code, year, title,
and a body. Content length is checked when provided for an uncompressed response.

Each validated download is saved through a temporary file and an atomic replacement.
A failed refresh preserves that file's previous contents. The command exits with
status 1 on failure; already completed files remain available, so the command can be
rerun. Invalid existing files require `--refresh`.

Successful commands print JSON containing downloaded/skipped counts and metadata for
all ten documents: document ID, code, title, filename, version, local path, original
GitHub URL, and SHA-256 of the original bytes. Metadata is derived from the local files
each time, rather than stored in sidecar files. No Git commit SHA is recorded.

## Chunk local documents

After downloading the ten documents, run:

```sh
uv run security-rag chunk
```

The command loads the embedding model's tokenizer on demand. The first run may
download `tokenizer.json` from Hugging Face; it does not download embedding weights.
For offline use, set `TOKENIZER_PATH` to a local copy of the matching
`BAAI/bge-small-en-v1.5` tokenizer. `TOKENIZER_REVISION` selects the Hugging Face
revision when no local path is supplied. Tokenizer contents are included in the
configuration hash, so changed tokenizer artifacts create distinct chunk revisions.

ATX headings define section boundaries relative to the document title, including
titles at `##`. A source-position scanner preserves original whitespace, repeated
heading occurrences, introductory content, and heading-like lines inside fences.
Oversized units use LangChain's token-aware `RecursiveCharacterTextSplitter` with
`split_documents`; source slices, IDs, and parent relationships remain explicit.

Parents contain at most 1,200 tokens including heading context. Children contain at
most 450 tokens for the **complete embedding input**, including the document/section
prefix, restored table headers or code fences, and special tokens. Counting uses the
matching tokenizer with truncation and padding disabled. Fitting Markdown blocks
remain intact; oversized blocks split at natural boundaries, then token offsets.
Original text and source ranges remain separate from restored Markdown syntax.

Parents never overlap or combine unrelated sections. Only children from the same
oversized heading unit and parent can overlap, by up to 60 tokens; overlap shrinks
when required to fit. Every child carries a deterministic UUIDv5 `parent_id`.
Source, parent, child, and canonical configuration hashes distinguish revisions;
unchanged input reproduces the same identifiers.

The command prints JSON with document, parent, and child counts, maximum token
lengths, and hashes. Each document's `parent_chunks` lists parent IDs and texts with
their child IDs and texts nested under `children`.
Parents and children remain in memory in the per-document `ChunkedDocument`
returned by the chunker. The `chunk` command is a preview: it writes no chunk files
and does not access PostgreSQL or Qdrant. Use `ingest` to persist parents in
PostgreSQL and child vectors in Qdrant. Answer generation fetches matching
parents directly from PostgreSQL.

## Structure and tests

`config.py` owns settings. `ingestion/manifest.py` defines the source allowlist,
`ingestion/downloader.py` handles HTTP and safe persistence, and `ingestion/loader.py`
validates local Markdown and derives document metadata. The CLI coordinates these
operations. `ingestion/markdown.py` tracks Markdown structure and source positions;
`chunker.py`, `chunk_models.py`, and `tokenizer.py` implement bounded chunks, metadata,
and token counting. Importing the package does not download documents or initialize
models.

Unit tests use temporary directories and mocked HTTP responses; they need neither
network access nor Docker, model downloads, or LLM credentials. They cover settings,
metadata and hashing, the manifest, download skip/refresh behavior, retries, invalid/incomplete
downloads, preservation of existing files, and CLI success/failure behavior. Chunking
tests cover relative/repeated headings, introductions, long sections, lists, tables,
fences, Unicode, source ranges, overlap boundaries, hashes, deterministic IDs, parent
links, and validation without writing chunk files. Ingestion tests use an isolated
in-memory Qdrant collection and a transactional parent-store stand-in. They cover initial dual-vector writes, deterministic repeated writes, failed
encoding/persistence, invalid parent references, and rejection of document updates.

Run the optional acceptance checks with the real model tokenizer and local corpus:

```sh
TEST_TOKENIZER_PATH=/absolute/path/to/tokenizer.json uv run pytest -q
```

These checks verify complete-input budgets, source coverage, deterministic output,
and in-memory parent resolution for all ten files, plus oversized structured blocks.
They perform no network calls and are skipped without `TEST_TOKENIZER_PATH`; corpus
cases also require the downloaded Markdown files.

Run PostgreSQL integration tests against the local development database:

```sh
# Use the same local connection URL as DATABASE_URL (do not commit it).
TEST_DATABASE_URL='<local PostgreSQL URL>' uv run pytest -q tests/test_postgres_store.py
# Optional: include checks against a live Qdrant instance.
TEST_QDRANT_URL=http://localhost:6333 uv run pytest -q tests/test_qdrant_live.py
# Verify the retry path against both live stores before merging storage changes.
TEST_DATABASE_URL='<local PostgreSQL URL>' TEST_QDRANT_URL=http://localhost:6333 \
  uv run pytest -q 'tests/test_postgres_store.py::test_ingestion_recovers_from_partial_child_upserts[live]'
```

PostgreSQL tests create and remove a unique disposable schema for each case, leaving
application tables untouched. They verify migrations and rollback, legacy-schema
adoption, pool limits and statement timeouts, parent round trips, Markdown fields,
batched lookup from a fresh pool, ingestion-state persistence, and recovery after
partial initial child writes. Qdrant tests create and remove an isolated test
collection. Both integrations are opt-in; default unit tests require no services.
Set both `TEST_DATABASE_URL` and `TEST_QDRANT_URL` to include the live dual-store tests.
They verify initial dual-vector creation, exact identifier filters, and recovery after
an interrupted child upsert. The retry test checks that parents are committed before
the first child write and that completion follows verification of both stores.
BM25 unit tests exercise the actual FastEmbed analyzer and weights
without downloading its unused stopword artifacts.

## OWASP attribution

The downloaded documents are by the OWASP GenAI Security Project / OWASP Foundation,
from *OWASP Top 10 for Large Language Model Applications*, version 2026.
The [source repository](https://github.com/GenAI-Security-Project/GenAI-LLM-Top10#license)
licenses this material under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The downloader makes no changes to the Markdown. Retain attribution and source/license
links when sharing it; indicate changes and apply the license's ShareAlike terms to
adapted OWASP material.

## Implementation checklist

- [x] Initialize the Python package, dependency lock, and development tooling.
- [x] Save the supplied implementation plan under `specs/`.
- [x] Phase 1: Settings, Docker Compose, document downloads, metadata, and tests.
- [x] Phase 2: Markdown-aware parent–child chunking and tokenizer validation.
- [x] Phase 3: PostgreSQL parent storage, local embeddings, and initial Qdrant child ingestion.
- [x] Phase 4: Dense and BM25 sparse vectors written together during initial ingestion.
- [x] Phase 5: Dense + BM25 hybrid retrieval, RRF, reranking, and Top-3 search API.
- [x] Phase 6: Grounded answers and source citations (live Ollama generation and citation smoke test passed with fixture retrieval).
- [x] Phase 7: Evaluation dataset, metrics, tests, and documentation (measured limitations are recorded in the evaluation guide).
- [ ] Phase 7.1: Reranker enhancements with reviewed labels, input-format and model comparisons, and held-out validation.
- [ ] Phase 8: Document updates for PostgreSQL parents and Qdrant children; design discussion first.

Implementation will follow the plan's package structure as each capability is
added. OWASP content must retain its attribution and comply with its source license.

## Evaluation

The fixed [20-question dataset and evaluation guide](evaluation/README.md) compare
dense-only, BM25-only, hybrid RRF, and hybrid with reranking on the same corpus.

```sh
uv run security-rag evaluate --validate-only
uv run security-rag evaluate --output evaluation/results/retrieval-v2.json
uv run security-rag evaluate --answers --output evaluation/results/full-v2.json
```

Reports include section-level candidate recall, Recall@3, Precision@3, Hit Rate@3,
MRR@3, graded nDCG@3, exact-code hits, stage timings, and answer and abstention
results. Correctness and semantic citation support use explicit review fields.

The isolated API-key rotation example can also be checked without any database or LLM:

```sh
uv run security-rag evaluate-reranker
```

It compares FastEmbed MiniLM L-6 and L-12 on the same fixed passages, including the
immediate-revocation decoy. Exact texts and measured results are in the evaluation guide.

## Evaluation results

The latest run scores all five metrics against the graded OWASP judgments on the
168-child index. [Top-3 retrieval report](evaluation/retrieval-report.md)

The 2026-12-11 baseline used version 1.0 of the 20-question dataset.
Retrieval relevance averages cover 16 answerable questions; exact-code hit rates
cover five code questions. The four unsupported cases are evaluated for abstention.

| Variant | Candidate Recall@20 | Recall@3 | MRR@3 | Exact-code hit@3 |
| --- | ---: | ---: | ---: | ---: |
| Dense | 93.75% | 75% | 0.6563 | 60% |
| BM25 | 81.25% | 68.75% | 0.6146 | 60% |
| Hybrid RRF | 93.75% | 75% | 0.7083 | 80% |
| Hybrid + reranking | 93.75% | 62.5% | 0.5625 | 60% |

Reranking lowered relevance on this small dataset and averaged 812 ms for the
reranker stage. A repeat after unchanged ingestion produced hybrid Recall@3 of
68.75% because tied RRF scores changed the third result for one question; the
reranked metrics stayed the same. Production still uses the configured reranker.
These measurements support investigating improvements, not a general claim that
reranking is ineffective.

The production Ask use case completed 12 of 20 requests, with eight generation
failures. All four unsupported questions triggered abstention. Of eight substantive
answers, four passed source-based assistant review for correctness and citation
support. That review is not independent human adjudication, and the evaluation
calls the use case rather than measuring HTTP transport. The unchanged ingestion
run completed all ten documents; stage totals were 12.213 s dense encoding,
0.037 s sparse encoding, 0.159 s parent persistence, and 0.555 s indexing.

In the isolated API-key check, both MiniLM L-6 and L-12 ranked the generic rotation
recommendation first, the create/update/verify/revoke procedure second, the
definition third, and immediate-revocation decoy last for both query variants.
The passages are synthetic reconstructions, so these results do not reproduce the
commenter's exact scores or ordering. Full scores, denominators, timing caveats,
review notes, and reproducible commands are in the [evaluation guide](evaluation/README.md).

## Enhancing the reranker

Phase 7.1 is planned; no model, input-format, rank-fusion, or production-default
change has been implemented as part of documenting it.

1. Review the failed questions and accept other genuinely supporting sections in a
   new label version. Preserve the existing baseline and add separate held-out
   questions before selecting changes.
2. Compare raw child text with document title + section heading + body as dedicated
   reranker inputs. Keep the same corpus, candidate pools, and Top-3 limit; validate
   full query/passage token budgets without silent truncation.
3. Compare the current MiniLM L-6 with L-12 across the corpus benchmark, then evaluate
   BGE reranker base if needed. Measure relevance, exact-code losses, CPU latency,
   memory use, and downstream answer support; a larger model is not assumed better.
4. If full replacement of hybrid order still loses useful evidence, evaluate combining
   the hybrid and cross-encoder ranks offline. Do not add their uncalibrated raw scores.
5. Consider domain fine-tuning only after collecting a larger, separately split
   dataset with both hard negatives (topically related but insufficient passages)
   and easier negatives. The current 20 questions are not sufficient justification.

Change one factor at a time and select configurations on development questions.
Promote a change only after a held-out comparison shows better relevance without
unacceptable exact-code losses, answer-support regressions, or CPU cost. Keep
hybrid-only retrieval as the comparator. Document unsuccessful experiments too.
See [Phase 7.1](specs/implementation-plan.md#phase-71--reranker-enhancements-planned).
