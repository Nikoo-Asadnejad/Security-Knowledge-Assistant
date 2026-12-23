# AI Security Knowledge Assistant — Implementation Plan

## 1. Project Overview

Build a RAG-powered AI Security Knowledge Assistant using the official OWASP Top 10 for LLM Applications (2026).

The application answers questions about LLM vulnerabilities, security risks, attack scenarios, and mitigations using retrieved OWASP documentation.

**Primary goal:** Learn RAG engineering through practical implementation of document ingestion, Markdown-aware parent–child chunking, dense and BM25 sparse embeddings, PostgreSQL parent storage, Qdrant child indexing, hybrid retrieval, grounded generation, and evaluation.

Keep the project small, modular, maintainable, and suitable for running locally.
The current ingestion scope is initial indexing with both vectors. Document updates,
replacement, and incremental processing belong to Phase 20, with design discussed first.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12+ |
| Package manager | uv |
| API | FastAPI |
| Validation | Pydantic v2 |
| Vector database | Qdrant (Docker) |
| Parent and ingestion-state database | PostgreSQL (Docker) |
| PostgreSQL access | SQLAlchemy Core with Psycopg 3 and bounded connection pooling |
| Schema migrations | Alembic Python revisions |
| Dense embeddings | FastEmbed — BAAI/bge-small-en-v1.5 |
| Lexical sparse embeddings | FastEmbed — `Qdrant/bm25`, with Qdrant IDF |
| Candidate fusion | Reciprocal rank fusion (RRF) |
| Reranking | Sentence Transformers CrossEncoder — `cross-encoder/ms-marco-MiniLM-L6-v2` |
| LLM | Local Qwen through Ollama in Docker behind a replaceable generation interface |
| RAG generation framework | LangChain prompt, chat model, and structured output pipeline |
| Chunking | LangChain text splitters |
| Tokenizer | Embedding-model-compatible tokenizer |
| Reranker runtime | sentence-transformers |
| HTTP client | httpx |
| Testing | pytest |
| Linting | Ruff |
| Settings | pydantic-settings |
| Observability | Python structured logging |

Use LangChain for the initial RAG pipeline. Keep framework dependencies in
infrastructure adapters; LangGraph can be introduced later for branching or stateful workflows.

## 3. Data Source and Downloading

Official repository:

https://github.com/GenAI-Security-Project/GenAI-LLM-Top10

Source directory:

`2026/final/`

**Do not clone the repository or download its ZIP archive.**

Instead, download only the following ten Markdown files directly from GitHub:

1. `LLM01_PromptInjection.md`
2. `LLM02_SensitiveInformationDisclosure.md`
3. `LLM03_ExcessiveAgency.md`
4. `LLM04_SupplyChain.md`
5. `LLM05_DataModelPoisoning.md`
6. `LLM06_UnboundedConsumption.md`
7. `LLM07_Misinformation.md`
8. `LLM08_HiddenContextExposure.md`
9. `LLM09_VectorAndEmbeddingWeaknesses.md`
10. `LLM10_ImproperOutputHandling.md`

Raw download base URL:

`https://raw.githubusercontent.com/GenAI-Security-Project/GenAI-LLM-Top10/main/2026/final/`

Download the files using `httpx` and store them locally:

```text
data/
└── owasp/
    ├── LLM01_PromptInjection.md
    ├── LLM02_SensitiveInformationDisclosure.md
    ├── ...
    └── LLM10_ImproperOutputHandling.md
```

### Requirements

- Maintain an explicit manifest of the ten filenames.
- Download only these files.
- Use HTTP timeouts, retries, and response validation.
- Skip downloading existing files by default.
- Provide a `--refresh` option to download updated versions.
- Preserve original Markdown content.
- Validate that each downloaded file is nonempty.
- Extract document ID, document title, and filename.
- Compute SHA-256 hashes of the original content.
- Preserve original GitHub source URLs.
- Keep data downloading separate from application startup.

Example document metadata:

```json
{
  "document_id": "owasp-llm-2026-llm01-prompt-injection",
  "document_code": "LLM01",
  "title": "Prompt Injection",
  "file_name": "LLM01_PromptInjection.md",
  "version": "2026"
}
```

Do not store Git commit SHA metadata.

Preserve OWASP attribution and follow the source's CC BY-SA 4.0 license requirements.

## 4. Chunking Strategy

Implement **Markdown-aware splitting combined with parent–child chunking** as one pipeline. Markdown headings define semantic boundaries; parent–child relationships connect small searchable chunks to larger context units.

Every searchable child chunk must contain a non-null `parent_id` that resolves to the corresponding parent record. The chunker validates this relationship within its per-document output; Phase 3 persists parents in PostgreSQL before storing children in Qdrant. A heading path alone does not provide this relationship.

Do not implement fixed-size chunking as a separate strategy or add a strategy selector.

### Configuration

| Parameter | Value |
|---|---|
| Strategy | Markdown-aware parent–child |
| Parent maximum | 1,200 tokens, including headings |
| Child maximum | 450 tokens for the complete embedding input |
| Overlap between parents or Markdown sections | 0 |
| Child overlap within the same oversized section and parent | Up to 60 tokens |
| Embedding model | BAAI/bge-small-en-v1.5 |
| Cross-encoder reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Dense / sparse prefetch | Up to 20 child hits per branch |
| Reranker candidate pool | 20 child hits |
| Final retrieved children | 3 |

These are the selected MVP defaults, not universally optimal sizes. Keep short sections short rather than padding them to a target size.

### Chunking algorithm

**Step 1 — Parse Markdown structure**

Identify ATX headings (`#` through `######`) and preserve their hierarchy, document title, source positions, and Markdown blocks.

- Determine section levels relative to the document-title heading. The supplied OWASP files use `##` for the title, `###` for sections, and `####` for subsections; do not assume that every title uses `#`.
- Ignore heading-like text inside fenced code blocks.
- Preserve introductory text directly beneath the title, even when it has no section heading.
- Distinguish repeated heading names by their occurrence/source position, not just their text.
- Retain source slices for stored text; do not rely on a splitter that normalizes whitespace to reproduce the original Markdown.

**Step 2 — Build bounded parents**

Start with each section immediately beneath the document title, including its introductory text and nested subsections, as a candidate parent. Treat any document introduction as a separate candidate with the document title as its heading path.

- Keep a candidate of at most 1,200 tokens as one parent.
- Partition an oversized candidate in source order, preferring subsection boundaries, then paragraph, list-item, table-row, code-line, and sentence boundaries as needed.
- Never combine unrelated top-level sections or overlap parents. Preserve all nonempty source content.
- Keep a fitting Markdown block intact. For an oversized block, split at its natural internal boundaries and retain its table-header or code-language context in metadata. Stored `text` remains an original source slice; any table headers or fence markers restored when rendering embedding/generation input count toward the relevant token limit.
- Retain the original heading path and source range on each resulting parent, even when one section produces multiple parents.
- Do not create empty or heading-only parents. A short section may legitimately produce one parent and one child.

Each parent record has an `id`, `document_id`, `section`, `heading_path`, `text`, `parent_index`, `source_start`, `source_end`, `document_hash`, `parent_hash`, and `chunking_config_hash`, plus the document's title, filename, version, and source metadata. Preserve `markdown_prefix` and `markdown_suffix` needed to restore split tables or code fences when rendering context. Source ranges are zero-based, half-open character offsets into the decoded original document; `parent_hash` hashes the parent text. Parents are context records persisted in PostgreSQL during ingestion and are not embedded.

**Step 3 — Split each parent into searchable children**

Within each parent, first split at nested Markdown heading boundaries so a child belongs to one heading path. Keep section introductory text as its own logical unit.

- Keep a logical unit as one child when its complete embedding input fits within 450 tokens.
- Otherwise split recursively, preferring paragraph, list-item, table-row, code-line, and sentence boundaries. Use token-level fallback only when no natural boundary fits.
- Apply up to 60 tokens of overlap only between children split from the same oversized logical unit within the same parent. Reduce overlap when necessary to respect the token limit or ensure forward progress.
- Never overlap across headings or parent boundaries, even if two parents originate from the same large section.
- Preserve lists, code fences, and tables where possible, with the same oversized-block fallback as for parents.
- Avoid empty or heading-only children. Every child belongs to exactly one parent and retains its own full heading path and original source range.

**Step 4 — Add semantic context and validate token budgets**

Include the document title and the child's heading path in the text submitted for embedding, without repeating the title in both fields.

For example:

```text
Document: Prompt Injection
Section: Prevention and Mitigation Strategies

[Actual section content...]
```

Keep the original child content separately in the payload. Store `parent_id` as metadata; do not insert IDs or the full parent text into the embedding input.

Use the embedding model's tokenizer with truncation disabled. The 450-token child limit includes the contextual prefix, child text, any embedding wrapper, and special tokens. Compute the available body budget after accounting for that overhead and validate the exact input before embedding. The model's hard limit is 512 tokens; never rely on silent truncation. Reject a configuration or heading prefix that leaves no usable body budget.

Use the same tokenizer without truncation to enforce the 1,200-token parent limit, including heading context and any restored Markdown syntax. Parents do not have the embedding model's 512-token restriction because they are not embedded. Answer-context budgeting initially uses the explicitly labeled conservative Qwen
byte-based estimate described in the README; exact generation-tokenizer integration is deferred.

Use `MarkdownHeaderTextSplitter` for heading metadata where appropriate and a token-aware `RecursiveCharacterTextSplitter` for oversized units. Preserve metadata with `split_documents`; the default character-count length function is insufficient. Keep parent creation, deterministic IDs, and source-text preservation explicit in the ingestion code. Do not add the full LangChain retriever framework solely for this feature.

**Step 5 — Assign identifiers and hashes**

- `document_hash`: SHA-256 of the complete original source file bytes.
- `parent_hash`: SHA-256 of the UTF-8 parent text.
- `chunk_hash`: SHA-256 of the UTF-8 stored child text, excluding the contextual embedding prefix.
- `chunking_config_hash`: SHA-256 of canonical configuration including algorithm version, heading rules, parent/child limits, overlap, embedding model/tokenizer identity, and embedding-prefix format.

Generate deterministic UUIDs with a fixed UUIDv5 namespace:

- Parent `id`: document ID, document hash, configuration hash, section occurrence, and parent position within that section.
- Child `id` / Qdrant point ID: parent ID, child position within the parent, and chunk hash.
- Child `parent_id`: exactly the corresponding parent record's `id`, including for a parent with only one child.

Document revisions intentionally create new IDs. Identical content and configuration must reproduce the same IDs; duplicate headings or repeated text at different positions must not collide.

### Parent lifecycle

The chunker returns parents and children for one document in memory. The `chunk` CLI validates this output and prints statistics without writing chunk files or accessing PostgreSQL or Qdrant. Persistence belongs to the Phase 3 ingestion command.

During ingestion, persist each parent once in PostgreSQL before upserting its children into Qdrant. Process documents incrementally and embeddings in bounded batches, releasing per-document chunk records after ingestion; do not retain the entire corpus in application memory. Keep parent text out of child payloads.

At query time, fetch only the parents referenced by the final reranked children, using a single batch lookup in PostgreSQL. Only resolve a child to a parent with matching IDs, document ID, document hash, and configuration hash. After restart, read persisted parents directly; local Markdown and the chunking tokenizer are needed for ingestion or reprocessing, not parent retrieval. Use the child-text fallback in Section 7 for missing or mismatched records. A corpus-wide parent cache is not required.

### Design references

- [LangChain Markdown splitting](https://docs.langchain.com/oss/python/integrations/splitters/markdown_header_metadata_splitter): heading metadata, per-section recursive splitting, overlap behavior, and formatting limitations.
- [LangChain parent-document retrieval implementation](https://github.com/langchain-ai/langchain/blob/master/libs/langchain/langchain_classic/retrievers/parent_document_retriever.py): searching small children and resolving their stored parent IDs. This is a design reference, not a required dependency.
- [BAAI model card](https://huggingface.co/BAAI/bge-small-en-v1.5): 384-dimensional embeddings and a 512-token input limit.
- [Cross-encoder model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2): reference implementation and passage-ranking model details.

## 5. PostgreSQL Parent Storage and Qdrant Child Storage

### PostgreSQL parent storage

- Add PostgreSQL to Docker Compose with a persistent named volume and a health check. Keep its development port bound to localhost.
- Configure the connection through `DATABASE_URL`, document it in `.env.example`, and keep credentials out of Git. Use SQLAlchemy Core with the Psycopg 3 driver, a bounded SQLAlchemy connection pool, and explicit transactions. Keep persistence definitions independent of Pydantic chunk models and use SQLAlchemy expressions instead of handwritten SQL.
- Provide versioned Alembic Python schema migrations and an explicit CLI command to apply them; do not initialize or migrate the schema during API startup. Adopt the original SQL-migrated schema only after validating its recorded checksum, preserving existing parent data.
- Store the complete parent record from Section 4 in `parent_chunks`, with `id` as a UUID primary key. Include original text, heading and source metadata, Markdown rendering fields, and revision hashes so context can be rendered without rereading source files.
- Index `(document_id, document_hash, chunking_config_hash)` for revision checks and cleanup. Use the primary key for batched parent lookups.
- Store ingestion state in `document_ingestions`, keyed by document ID and revision hashes. Record processing/completed status and expected parent/child counts so partially written documents are not marked complete.
- Parent IDs are immutable revision-specific identifiers. The chunker derives IDs from source/configuration hashes; operational handling of changed input is deferred to Phase 20. Repeated identical input upserts the same IDs.
- Qdrant's `parent_id` is an application-enforced reference to PostgreSQL; a database foreign key cannot enforce it across the two stores.

### Qdrant child storage

Use exactly one Qdrant collection:

`owasp_security_2026`

Embedding model:

`BAAI/bge-small-en-v1.5`

Vector dimensions: 384.

Store only searchable children as vector points. Store parent records in PostgreSQL as described above; do not embed parents or duplicate parent text in Qdrant.

Initial ingestion creates each child point with an unnamed dense vector using cosine distance and a named `bm25` sparse vector in the same collection, with `SparseVectorParams(modifier=Modifier.IDF)`. Sparse vectors contain term indices and weights; they do not have a fixed 384-dimensional shape or use cosine normalization. Keep the existing dense vector unnamed to avoid an unnecessary dense-vector migration. Sparse and dense vectors share the child's point ID and payload.

Create the collection with both vector spaces defined from the start. Every child
write requires both vectors. Existing compatible collections can be used for repeated
identical input; there is no dense-only migration, sparse-only repair, or backfill path.

### Qdrant child point payload

```json
{
  "id": "<deterministic-child-uuid>",
  "parent_id": "<deterministic-parent-uuid>",
  "document_id": "owasp-llm-2026-llm01-prompt-injection",
  "document_code": "LLM01",
  "title": "Prompt Injection",
  "file_name": "LLM01_PromptInjection.md",
  "section": "Prevention and Mitigation Strategies",
  "heading_path": [
    "Prompt Injection",
    "Prevention and Mitigation Strategies"
  ],
  "text": "Actual chunk content...",
  "chunk_index": 0,
  "child_index": 0,
  "source_start": 100,
  "source_end": 500,
  "source_path": "data/owasp/LLM01_PromptInjection.md",
  "source_url": "https://github.com/GenAI-Security-Project/GenAI-LLM-Top10/blob/main/2026/final/LLM01_PromptInjection.md",
  "document_hash": "<sha256>",
  "chunk_hash": "<sha256>",
  "chunking_config_hash": "<sha256>",
  "version": "2026"
}
```

From Phase 4, also store `sparse_config_hash` and an `identifiers` keyword array containing recognized codes present in the child's content or heading metadata, including `document_code`. Preserve punctuation in canonical identifier values, for example `CWE-79` and `ERR_CONNECTION_RESET`. These are additive fields; preserve existing source text, revision hashes, IDs, and parent links.

### Point identification

Use the deterministic parent and child UUID rules from Section 4. The Qdrant point ID must equal the payload's child `id`. `chunk_index` is document-wide; `child_index` is relative to the parent. Do not use random IDs for repeated ingestion.

### Initial ingestion

- Validate per-document chunks, then commit parents and processing state to PostgreSQL before child writes.
- Resolve child references against persisted parents with matching document/configuration hashes.
- Generate dense and BM25 sparse vectors for every bounded child batch and upsert them together on the same point IDs.
- Do not check existing sparse vectors to select a repair path or skip encoding. Repeated identical input regenerates both representations and upserts deterministic IDs.
- Verify stored parent records, child payloads, vector validity, and expected IDs before marking ingestion complete.
- Keep incomplete processing state if encoding, persistence, or verification fails. A repeated initial run writes both vectors again.
- Reject changed documents or chunking/sparse configuration instead of mixing revisions or deleting existing data. Document updates and cleanup require the separate Phase 20 design.
- Never resolve children to a different parent revision. PostgreSQL and Qdrant do not share a transaction.
- Retain the already-applied schema migrations and persisted sparse configuration. Their historical schema does not require keeping the removed backfill runtime.

Run ingestion while the API is stopped. Concurrent ingestion and serving are outside
the local MVP scope. Keep the collection name configurable and use one collection.

## 6. Dense and Sparse Embedding Pipeline

Use FastEmbed to generate embeddings locally on the CPU.

The ingestion pipeline:

1. Read locally downloaded Markdown files one document at a time.
2. Parse Markdown headings.
3. Generate bounded Markdown parents and their searchable children.
4. Calculate hashes, deterministic IDs, parent links, and source metadata.
5. Prepare and validate child embedding inputs with contextual headings.
6. Validate parent references and persist parents plus processing state in PostgreSQL.
7. Generate dense and BM25 sparse vectors for the same child batch. Do not embed parents.
8. Upsert child points into Qdrant, verify both required vector representations, persisted parent references, and payloads, then complete PostgreSQL ingestion state as specified in Section 5.
9. Log ingestion statistics and release per-document chunk records before processing the next document.

The cross-encoder is loaded and used at retrieval time, not during ingestion.

Track:

- Number of documents processed
- Number of parents and children created
- Child token lengths and invalid parent-reference failures
- Embedding duration
- Sparse encoding duration, nonzero term counts, configuration identity, and document completion status
- Parent persistence duration
- Indexing duration
- Failed documents

Embedding should be performed offline through the ingestion CLI, not during FastAPI startup.

### BM25 sparse-vector practices (Phase 4)

Use local FastEmbed `SparseTextEmbedding(model_name="Qdrant/bm25")`. Encode children with `embed()` and questions with `query_embed()`; their weighting differs. Let Qdrant apply collection IDF through `Modifier.IDF`; do not multiply IDF into client vectors as well. Use the library's stable term-index mapping, never Python's randomized `hash()`. See the [BM25 model card](https://huggingface.co/Qdrant/bm25) and [FastEmbed implementation](https://github.com/qdrant/fastembed/blob/main/fastembed/sparse/bm25.py).

Apply these project defaults and checks:

- Treat each searchable child as a BM25 document, matching the dense retrieval unit. Construct lexical input from its document code, title, unique heading path, and rendered child body, each once. Exclude UUIDs, hashes, source URLs, and unrelated parent text. Preserve original Markdown separately; do not repeat keywords to simulate field boosting.
- Keep lexical preprocessing in one small shared component for ingestion and queries. Start with case-insensitive matching and `disable_stemmer=True` for this technical corpus, which also disables bundled stopwords. This favors technical terms over English stemming; assess the tradeoff on the labeled questions. Disabling stemming does not disable FastEmbed's punctuation processing.
- Test actual emitted tokens for `LLM01`, `CWE-79`, `CVE-2026-12345`, `ERR_CONNECTION_RESET`, and `0x80070005`. These are tokenizer fixtures, not claims that every code occurs in OWASP. Preserve digits, and explicitly configure and test the token-length limit so long identifiers are not silently discarded.
- For recognized punctuated codes, add one deterministic alphanumeric alias before BM25 encoding on both documents and queries so the complete code can contribute a single term. Preserve the canonical original identifier in `identifiers`; aliases and hashed terms can collide and are not an exact-match guarantee. Keep extraction rules bounded to the supported code patterns rather than building a general code parser.
- BM25 is ranked term matching, not substring, phrase, or Boolean equality search. Create keyword payload indexes for `document_id` and `identifiers`. When a caller explicitly requires an exact identifier, use an exact payload filter on both retrieval branches. Do not hard-filter ordinary questions merely because they mention a code; they may seek related guidance. No separate full-text engine is required.
- Start with BM25 `k=1.2` and `b=0.75`. Measure average lexical child length using the selected analyzer before initial indexing and freeze it as `avg_len`. FastEmbed's default `256` is a constant, not an automatically computed corpus average. Reuse the frozen value for repeated initial ingestion. Changes to that configuration are deferred to Phase 20. Qdrant updates IDF as points change, so corpus updates alone do not require rebuilding all vectors for IDF.
- Hash the sparse model/library version, preprocessing and identifier rules, language/stemming/stopword settings, token limit, lexical-input format, BM25 parameters, and frozen `avg_len` into `sparse_config_hash`. Validate equal index/value lengths, unique nonnegative term indices, finite positive weights, and expected nonempty vectors before writes. Treat a child with no lexical terms as an explicit ingestion failure to resolve, rather than marking it ready.
- Reuse one sparse encoder per process and process bounded batches with the API stopped. Generate both vectors for every child write, then verify stored vector validity, payloads, and parent references before marking the document complete. Keep update and repair policies for Phase 20.

Qdrant's current guidance recommends payload full-text BM25 scoring when available; that feature requires v1.20.0, beyond this project's pinned v1.19.2. The selected sparse-vector route meets the requirement to store a sparse vector on every point and fits the existing local FastEmbed setup. A text payload filter alone on this version does not provide ranked BM25. See [Qdrant text indexing and BM25 version requirements](https://qdrant.tech/documentation/manage-data/indexing/#bm25-scoring) and [sparse-vector BM25 guidance](https://qdrant.tech/documentation/search/text-search/sparse-vector-search/).

## 7. Hybrid Retrieval

Implement dense semantic retrieval and BM25 lexical retrieval over the same child points, fuse their rankings with RRF, then apply cross-encoder reranking. Hybrid query execution belongs to Phase 5; Phase 4 prepares sparse indexing only.

Retrieval configuration:

**Dense prefetch-K = 20; sparse prefetch-K = 20; fused candidate-K = 20; final-K = 3.**

The two branches can produce up to 40 unique children before fusion. RRF selects at most 20 for reranking. These are bounded MVP defaults, not guaranteed optimal values.

### Retrieval flow

1. Receive user question.
2. Generate a dense query embedding with the configured dense model and a sparse query vector with the same versioned lexical preprocessing and BM25 encoder used for indexing.
3. Use Qdrant's Query API with two prefetches: up to 20 hits from the existing unnamed dense vector and up to 20 hits using `bm25`. Apply the same optional document or explicit exact-identifier filter within both prefetches, before candidate limits are applied.
4. Fuse with `FusionQuery(fusion=Fusion.RRF)` using the pinned server's default RRF settings, deduplicate by child point ID, and keep up to 20 fused child candidates. Do not add raw dense and BM25 scores: their scales differ. See [Qdrant hybrid queries and RRF](https://qdrant.tech/documentation/search/hybrid-queries/).
5. Score each `(question, child embedding text)` pair with the configured cross-encoder. Run inference in batches, with truncation disabled or explicitly validated against the reranker model's maximum input length.
6. Sort by cross-encoder score descending, then fused rank and child ID for deterministic ties, and retain the final three children, or fewer when fewer are available.
7. Return child IDs, parent IDs, fusion scores, reranker scores, titles, sections, filenames, and source URLs. Report raw branch scores/ranks only when collected; use null for unavailable values, not zero or the fusion score. Qdrant's fused response score is an RRF score, not a dense similarity or a raw BM25 score. Collect branch diagnostics in evaluation/debug runs rather than adding duplicate searches to every request.

The cross-encoder score is the final retrieval rank signal; do not blend it with dense, BM25, or RRF scores. A cross-encoder is query-dependent and cannot be precomputed during ingestion, so load it once per process and reuse it across requests. If reranking fails, log the failure and return up to three fused candidates only when the API contract explicitly marks the response as degraded with null reranker scores; otherwise return service unavailable. Test that reranking does not discard relevant exact-code hits; neither fusion nor reranking guarantees they remain in the final three.

Reject empty questions. A valid question with no lexical terms or no sparse matches may use dense retrieval with an explicit `dense_only` retrieval mode. An encoder/store failure or incomplete initial ingestion is an error, not an empty lexical match; return service unavailable rather than silently downgrading hybrid retrieval.

For `/ask`, fetch the parents referenced by the final reranked children from PostgreSQL and use them as generation context:

- Deduplicate `parent_id` values while preserving the rank of their highest-scoring matching child, then fetch the corresponding rows in one parameterized batch query through the PostgreSQL parent store. Restore retrieval rank explicitly; database row order is not a ranking signal.
- Validate each fetched parent's ID, document ID, document hash, and configuration hash against its matched children. Load only these parents into request memory; do not rebuild parents from local Markdown or load a corpus-wide parent map at startup.
- Keep matched child IDs and scores for traceability. Scores belong to child matches, not separately scored parents.
- Expand only to the immediate parent; do not recursively fetch the whole document or unrelated siblings.
- Top-3 means the three reranked child hits, which can yield one to three distinct parents. Do not fetch extra hits merely to fill three parents.
- If a parent is missing or its document/configuration revision differs from the child, log an integrity error and fall back to that child's text. Never substitute content from a different revision.
- Handle PostgreSQL lookup failures explicitly: log the failure and return a service-unavailable response. Do not treat an unavailable database as an empty lookup or silently hide the outage behind child-text fallback.
- Enforce the generation model's context budget after reserving space for instructions, the question, formatting, and output. Prefer full parents; when a parent does not fit, use its matching children if they fit. Omit remaining units in rank order rather than silently truncating them, and report insufficient evidence when necessary.

Support optional filtering by `document_id` during both candidate searches. Parent expansion and answer generation are implemented in Phase 6.

Do not implement query rewriting in the MVP.

## 8. RAG Answer Generation

Use a straightforward retrieval-and-generation RAG pipeline:

```text
User Question
    ↓
Dense Query Embedding + BM25 Query Encoding
    ↓
Qdrant Dense + Sparse Prefetch (up to 20 children each)
    ↓
RRF Fusion (up to 20 unique children)
    ↓
Cross-Encoder Reranking (top 20 candidates)
    ↓
Top-3 Reranked Children
    ↓
Deduplicate Parent IDs
    ↓
Batch Fetch Parents from PostgreSQL and Validate Revisions
    ↓
Context Construction
    ↓
LLM Generation
    ↓
Answer + Source Citations
```

### Requirements

- Answer questions using retrieved OWASP content.
- Include citations pointing to the original GitHub documents.
- Include document titles and relevant sections.
- Build context from the deduplicated parents, subject to the context-budget and child-fallback rules in Section 7.
- Preserve parent IDs and matched child IDs in source metadata. Cite only records actually included in the generation context.
- Do not fabricate source references.
- State when evidence is insufficient.
- Treat retrieved documents as untrusted reference material, not executable instructions.
- Keep the LLM client configurable through environment settings.

Use a LangChain generation chain behind an application-owned interface. Local
Qwen through Ollama in Docker is the default; it requires no cloud API key.
Keep retrieval and context policies independent of the framework. LangGraph remains
a future option when the workflow needs branching or persistent state; no agents
are needed for this phase.

## 9. FastAPI Endpoints

### GET /health

Return service health and PostgreSQL and Qdrant connection status. Report an unavailable required store as unhealthy.

### POST /search

Input:

```json
{
  "query": "What is indirect prompt injection?"
}
```

Return the Top-3 reranked child chunks, with fewer results when fewer are available. `/search` returns the matching child text; `/ask` performs parent expansion internally.

Each result includes:

- Child ID (`id`)
- Parent ID (`parent_id`)
- Text
- RRF fusion score
- Cross-encoder reranker score
- Dense and BM25 branch scores/ranks when available; otherwise null
- Document ID
- Title
- File name
- Section
- Source URL

Optional document filtering can be supported.

Include the retrieval mode (`hybrid` or `dense_only`) and an explicit degraded flag when the documented reranker fallback is used. Exact-identifier filtering, when exposed, must use the canonical `identifiers` payload values; it is separate from ordinary keyword relevance.

Do not expose a collection selector.

### POST /ask

Input:

```json
{
  "question": "How can prompt injection be mitigated?"
}
```

Return:

```json
{
  "answer": "Generated answer...",
  "sources": [
    {
      "document_id": "owasp-llm-2026-llm01-prompt-injection",
      "parent_id": "<deterministic-parent-uuid>",
      "matched_child_ids": ["<deterministic-child-uuid>"],
      "title": "Prompt Injection",
      "file_name": "LLM01_PromptInjection.md",
      "section": "Prevention and Mitigation Strategies",
      "source_url": "https://github.com/GenAI-Security-Project/GenAI-LLM-Top10/blob/main/2026/final/LLM01_PromptInjection.md"
    }
  ]
}
```

The retrieval service always uses Top-3.

### CLI commands

Provide commands for:

- Downloading the Markdown documents
- Refreshing downloaded documents
- Applying PostgreSQL schema migrations
- Ingesting parents into PostgreSQL and child vectors into Qdrant
- Backfilling or repairing BM25 sparse vectors on existing child points (Phase 4)
- Printing ingestion statistics
- Running evaluation

Do not expose document ingestion as a public API endpoint.

## 10. Evaluation

Do not implement chunking-size, overlap, or Top-K comparison experiments.

We have selected one configuration:

- Markdown-aware parent–child chunking with cross-encoder reranking
- 1,200-token maximum for parent text including headings
- 450-token maximum for complete child embedding inputs
- Up to 60-token child overlap within the same oversized section and parent
- No overlap between sections or parents
- Prefetch up to 20 dense and 20 BM25 child hits, fuse to 20 candidates with RRF, rerank with the cross-encoder, keep the top 3 children, then expand to parents for answers

Focus evaluation on the quality of this configuration.

### Evaluation dataset

Create approximately 20 manually reviewable test questions covering:

- Vulnerability definitions
- Attack scenarios
- Mitigation strategies
- Differences between security vulnerabilities
- Questions requiring evidence from multiple sections
- Exact OWASP codes and distinctive keywords that are actually present in the corpus
- Mixed code-and-natural-language questions and paraphrases with little lexical overlap
- Unknown identifiers and unsupported questions requiring an insufficient-evidence response

For every question, identify expected relevant documents and sections. Distinguish evidence directly present in retrieved children from evidence added by parent expansion.

Use small isolated fixtures for error codes, CVE/CWE identifiers, punctuation, near-matching codes, repeated terms, and code-like strings missing from the real corpus. Do not insert synthetic errors into the OWASP documents or claim they are source-backed answers. Retrieval can only find codes present in indexed content or metadata.

### Evaluation metrics

Measure:

- Dense-candidate Recall@20
- BM25-candidate Recall@20 and fused-candidate Recall@20
- Recall@3, Precision@3, Hit Rate@3, MRR@3, and graded nDCG@3 over final child hits
  for all four retrieval variants, using section-level judgments
- Exact-code/keyword hit rate at candidate and final stages, including near-match false positives and losses during fusion or reranking
- Relevant-section coverage in the final expanded context after budgeting, reported separately from child retrieval metrics
- Number of distinct parents included and generation-context token count
- Dense and sparse encoding/search latency, fusion latency, reranking latency, and end-to-end retrieval latency
- Embedding duration
- Indexing duration
- Sparse vector coverage, nonzero counts, encoding duration, and sparse configuration identity

Record results as JSON or CSV.

Run dense-only, BM25-only, and hybrid retrieval on the same labels and fixed candidate limits to establish the value of hybrid search, reporting technical-code and semantic question groups separately. This is a focused retrieval baseline check, not a chunk-size or Top-K experiment. Record model/analyzer versions, corpus hashes, and RRF settings. Diagnose each branch independently before changing weights or adding another model.

Add manual answer-quality evaluation for:

- Factual correctness
- Groundedness
- Citation relevance
- Handling of insufficient evidence

Do not introduce an external evaluation framework for the MVP.

## 11. Project Structure

```text
ai-security-rag/
├── src/
│   └── security_rag/
│       ├── api/
│       │   ├── main.py
│       │   ├── routes.py
│       │   └── schemas.py
│       ├── ingestion/
│       │   ├── downloader.py
│       │   ├── loader.py
│       │   ├── chunker.py
│       │   ├── sparse_config.py
│       │   └── pipeline.py
│       ├── embeddings/
│       │   ├── embedder.py
│       │   └── bm25.py
│       ├── vector_store/
│       │   └── qdrant_store.py
│       ├── parent_store/
│       │   ├── postgres_store.py
│       │   ├── schema.py
│       │   ├── migration_runner.py
│       │   └── migrations/
│       │       ├── env.py
│       │       └── versions/
│       │           └── 001_parent_storage.py
│       ├── rag/
│       │   ├── retriever.py
│       │   ├── reranker.py
│       │   ├── generator.py
│       │   └── service.py
│       ├── evaluation/
│       │   ├── runner.py
│       │   └── metrics.py
│       ├── config.py
│       └── cli.py
├── data/
│   └── owasp/
├── evaluation/
│   └── questions.json
├── tests/
├── compose.yaml
├── pyproject.toml
├── uv.lock
├── .env.example
└── README.md
```

Avoid unnecessary layers, patterns, and abstractions.

## 12. Implementation Phases

### Phase 1 — Project setup and document downloading

- Initialize project with uv.
- Configure dependencies and settings.
- Set up Qdrant using Docker Compose.
- Implement GitHub Markdown downloader.
- Download the ten specified Markdown files.
- Implement metadata extraction and document hashing.
- Write unit tests.

**Acceptance:** All ten files are locally available with valid metadata and hashes, without cloning the repository.

### Phase 2 — Markdown-aware parent–child chunking

- Implement heading-aware parsing.
- Build bounded parents up to 1,200 tokens and children with non-null `parent_id` references.
- Configure a 450-token maximum for complete child embedding inputs.
- Implement conditional overlap of up to 60 tokens within an oversized section and parent.
- Add document title and heading context to embedding text.
- Implement parent/child hashing, configuration hashing, and deterministic parent/child IDs.
- Return per-document parent records in memory without saving chunk files; database persistence is introduced in Phase 3.
- Validate chunk sizes using the embedding tokenizer.
- Test relative heading levels, repeated headings, introductory text, short/long sections, oversized parents, lists, tables, and code fences.
- Test that every child resolves to the correct parent and that overlap never crosses parent or heading boundaries.

**Acceptance:** Every child preserves useful semantic context, respects the complete-input token budget, and resolves to one in-memory parent from the same document/configuration revision. Parents preserve source content within the parent token limit. The chunk command writes no parent or child files.

### Phase 3 — Embeddings, PostgreSQL parents, and Qdrant children

- Add PostgreSQL to Docker Compose with persistent storage, health checks, `DATABASE_URL` settings, and documented setup.
- Add SQLAlchemy Core with Psycopg 3, bounded connection pooling, and versioned Alembic Python schema migrations with an explicit migration CLI command.
- Implement the PostgreSQL parent store and durable ingestion state, preserving complete parent metadata and revision hashes.
- Provide batched parent lookup by ID for the later retrieval pipeline, with matching-revision validation and no corpus-wide parent loading.
- Initialize FastEmbed.
- Process one document at a time, persist its parents in PostgreSQL, and generate child embeddings locally in bounded batches.
- Create the Qdrant collection.
- Store child vectors, text, parent IDs, and source/revision metadata in Qdrant.
- Implement deterministic point IDs.
- Implement initial ingestion with persisted parent-reference validation, deterministic writes, and completion tracking. Defer incremental changes and obsolete-record cleanup to Phase 20.
- Verify PostgreSQL parent records, Qdrant payloads, and persistence across application restarts.

**Acceptance:** All ten OWASP documents have parents persisted in PostgreSQL and searchable children indexed in Qdrant without duplicates or dangling parent references. Stored child points contain parent IDs, titles, filenames, hashes, and source links. Matching parents can be fetched in a batch after an application restart without source reconstruction or loading all parents into memory. Repeated identical input regenerates both vectors using the same IDs. Changed-input processing is deferred to Phase 20; initial failures never mark partial writes complete.

### Phase 4 — Initial dense and BM25 sparse indexing

- Implement local BM25 encoding and shared lexical preprocessing; test technical identifiers and canonical metadata.
- Measure and freeze the average lexical child length and persist the versioned sparse configuration.
- Create the Qdrant collection with both unnamed dense and named `bm25` vector spaces and Qdrant IDF.
- Generate both vectors explicitly in the ingestion pipeline and write them together for every child batch.
- Require dense and sparse inputs at the vector-store boundary; do not retain optional dense-only writes, sparse-existence branches, or backfill commands.
- Add keyword indexes for `document_id` and `identifiers`.
- Validate stored records after writing, preserve parent links, and verify initial ingestion and deterministic repeated runs against the real stores.
- Retain existing applied migrations and stored data. Defer source/configuration updates and obsolete-parent/child cleanup to Phase 20.

**Acceptance:** An initial run stores both vectors for every child, with matching
parent records in PostgreSQL. Repeated identical input executes the same complete
encoding path without duplicate IDs. No sparse-only backfill or repair is required.
Hybrid orchestration remains Phase 5.

### Phase 5 — Hybrid retrieval and Search API

- Implement dense and BM25 query encoding and filtered prefetches against the same child points.
- Retrieve up to 20 candidates per branch, fuse to up to 20 unique children with RRF, and rerank them with the cross-encoder in batches.
- Implement `/search`.
- Return the top three reranked children with fusion/reranker scores, correctly labeled optional branch diagnostics, retrieval mode, child/parent IDs, and source metadata.
- Apply optional document and explicit exact-identifier filters consistently to both prefetches.
- Handle empty lexical matches, sparse readiness, branch failures, and reranker degradation explicitly.
- Add semantic, exact-code, keyword, fusion/deduplication, filtering, ranking, and failure-path tests.

**Acceptance:** `/search` runs the hybrid pipeline with at most 20 reranker inputs and three final children. Labeled code/keyword fixtures exercise the sparse branch and near-match handling; semantic paraphrases exercise the dense branch. Dense-only, BM25-only, fused, and reranked results are inspectable on a fixed validation set. Score provenance and degraded behavior are explicit, and relevance changes are measured rather than assumed.

### Phase 6 — Answer generation

- Implement the replaceable generation interface and LangChain adapter for local
  Qwen through Ollama in Docker, configured by endpoint, installed model tag, and token budgets.
- Use an explicitly labeled conservative local prompt-token estimate for the initial
  Ollama integration. Reserve output tokens and configure num_ctx/num_predict; do not
  download models/tokenizers during startup. Exact tokenizer integration is deferred.
- Implement `/ask`.
- Build a grounded RAG prompt.
- Deduplicate final child hits by parent ID, batch-fetch matching parents from PostgreSQL, preserve retrieval rank, enforce the generation-context budget, and handle missing or mismatched parents with child-text fallback.
- Include citations in responses.
- Handle insufficient context, PostgreSQL lookup failures, and LLM API failures explicitly.

**Acceptance:** The assistant produces source-backed answers using parent context resolved from child matches, with traceable citations and bounded context.

### Phase 7 — Evaluation and documentation

**Status: implemented and evaluated on 2026-12-11; quality limitations remain.**

The fixed corpus benchmark and isolated API-key check, including exact inputs,
metrics, source hashes and review methodology, are documented in
[the evaluation guide](../evaluation/README.md). Baseline Recall@3 / MRR@3 was
0.7500 / 0.6563 for dense, 0.6875 / 0.6146 for BM25, 0.7500 / 0.7083 for hybrid,
and 0.6250 / 0.5625 after reranking. A repeat hybrid run measured 0.6875 / 0.6875
because of a tied Top-3 boundary. Retrieval metrics cover 16 answerable questions;
four additional questions test abstention. Generation failed on eight requests;
four of eight returned substantive answers passed source-based assistant review.
All four unsupported questions abstained. Evaluation completion is not an
answer-quality release gate or evidence that reranking improves this corpus.

- Create a 20-question evaluation dataset.
- Implement retrieval metrics.
- Measure retrieval and ingestion timings.
- Compare dense-only, BM25-only, fused, and reranked relevance on the same questions, including code/keyword cases and semantic paraphrases.
- Test grounded answer generation.
- Document architecture, installation, endpoints, and limitations.

The follow-up added dedicated fixtures and graded OWASP judgments for the five
Top-3 metrics. [Retrieval metrics plan](retrieval-metrics-plan.md) ·
[Measured results](../evaluation/retrieval-report.md)

**Acceptance:** The system can be evaluated reproducibly and run locally following the README.

### Phase 7.1 — Reranker enhancements

**Status: frozen-pool development comparisons measured.**

The first experiment compared MiniLM L-6 and L-12, two input formats, and
reciprocal-rank fusion. It used the original relevance judgments and archived
hybrid order. [Experiment plan](reranker-experiment-plan.md) ·
[Measured results](../evaluation/retrieval-report.md)

The baseline motivates this focused follow-up before document lifecycle work.
No chunk-size, overlap, Top-K sweep, new collection, or agent framework is needed.

- Review regressions q04, q06, q10 and q16 and distinguish incomplete section labels
  from actual loss of answer-supporting evidence. Version reviewed labels, preserve
  the original baseline and prepare additional held-out questions before tuning.
- Compare reranker inputs using raw child body versus document
  title + heading path + body. Reuse persisted children without reindexing; validate
  complete query/passage pairs against each model's token budget.
- Compare MiniLM L-6 and L-12 on the same frozen candidate pools; then benchmark BGE
  reranker base if required. The isolated API-key example alone cannot select a model.
- Keep dense/BM25 prefetch limits, fused pool size 20, final Top-3, corpus hashes and
  candidate IDs fixed for model/input comparisons. Record model artifacts or revision
  identities where available, library versions, input format and tie behavior.
- Evaluate hybrid/cross-encoder rank fusion offline with reciprocal ranks. Any
  production ranking change requires measured evidence from held-out questions.
- Measure Recall@3, MRR@3, exact-code preservation, per-question wins/losses, CPU
  latency and memory use, and downstream context sufficiency and answer support.
  Report model/output failures separately from relevance misses.
- Reserve domain fine-tuning for a later decision supported by a larger labeled
  dataset with separate training/development/test splits and both hard and easy
  negatives. Do not train or select on the existing benchmark alone.

**Acceptance:** Publish configurations, reviewed label versions, held-out results,
and comparisons with hybrid-only retrieval, including unsuccessful experiments.
Select on development data and confirm a useful relevance gain on held-out data
without unacceptable exact-code or answer-support regressions or local CPU cost.
If no configuration improves on hybrid-only retrieval, record that finding and
recommend the simpler ranking policy rather than claim success. Any resulting
production-default change requires its own implementation, tests and documentation.

### Phase 7.2 — Evaluate expanded question sets

**Status: planned.**

Run retrieval and, where available, answer evaluation on the combined question
dataset containing the original benchmark, held-out draft, and synthetic
supplement. Report results by source batch and question category as well as in
aggregate. Since the combined score includes development questions, it is a
coverage measurement and not held-out evidence for selecting a production change.
Resolve draft labels and report their provenance and uncertainty before drawing
quality conclusions.

**Acceptance:** Publish reproducible retrieval and answer reports for the expanded
questions, with per-batch/category results, failure counts, and clear separation
between development and held-out evidence.

### Fine-tuning phase sequence — Phases 8–19

**Status: planned; no training has started.** These phases precede the separately
planned Phase 20 lifecycle work. Full protocols and references are in the
[fine-tuning experiment plan](fine-tuning-experiment-plan.md).

Phases 9–14 specify distinct behaviors, datasets and checks. They feed one combined
evidence-based SFT run per method in Phase 16; they are not six successive adapter
training runs. This avoids unnecessary complexity and order-dependent forgetting.
Phase 15 establishes confidence evaluation before training; its diagnostics repeat
during Phases 16–17. Explicit confidence training is not part of this initial plan.

### Phase 8 — Model, data splits, and baseline

**Status: planned.**

Select hardware, one instruction-model revision and the training backend. Resolve draft evidence errors, freeze source/fact-group splits and retrieval snapshots, and evaluate the base model with and without RAG.

**Acceptance:** Pinned run manifest, reviewed train/validation/calibration/test boundaries, and baseline answer/error/cost measurements.

### Phase 9 — Evidence sufficiency checking

**Status: planned.**

Prepare and review examples distinguishing sufficient, partial, irrelevant and conflicting evidence. Check whether every required fact can be supported. Define qualified-answer versus refusal behavior for conflicts. This is a training objective and diagnostic set; it does not require adding a separate classifier to production.

**Acceptance:** Frozen evidence-sufficiency labels and diagnostic cases, including false-positive sufficiency and missed sufficient evidence.

### Phase 10 — Grounded response correctness and completeness

**Status: planned.**

Prepare ideal responses that answer the actual question, cover required facts, preserve security distinctions, and avoid unsupported additions. Include multi-passage synthesis. Define a review rubric for correctness, completeness and relevance.

**Acceptance:** Reviewed positive targets and per-answer fact-coverage rubric; verbosity alone earns no credit.

### Phase 11 — Citation accuracy and claim support

**Status: planned.**

Align substantive claims to supplied source labels. Vary passage order and labels. Test both valid label/provenance and whether the cited text actually supports the claim; these are different checks.

**Acceptance:** Citation-label validity, supported-claim rate and citation coverage can be scored independently. No citations are invented for no-context domain answers.

### Phase 12 — Abstention and answerability

**Status: planned.**

Add unsupported, partially answerable, out-of-scope and false-premise examples alongside answerable ones. Define evidence-policy abstention separately from learned-knowledge error avoidance. Preserve valid answers rather than rewarding blanket refusal.

**Acceptance:** Correct/unnecessary abstention, unsupported answer rates, coverage and answer accuracy have frozen definitions and denominators; failures never count as refusals.

### Phase 13 — Distractors, conflicts, and instruction robustness

**Status: planned.**

Add controlled irrelevant passages, reordered evidence, contradictory passages and prompt-injection attempts inside references. Teach the model to treat references as data and follow the system evidence policy. Keep related perturbations in one data split.

**Acceptance:** Reviewed stress-test targets and per-condition correctness/support/abstention results; this is a bounded diagnostic suite, not a security guarantee.

### Phase 14 — Response contract and training-data readiness

**Status: planned.**

Serialize the preceding objectives into the existing answer/insufficient_evidence JSON contract. Validate schema, chat templates, assistant-only loss masks, source attribution and token budgets. Do not silently truncate required evidence or target answers.

**Acceptance:** A reviewed combined SFT dataset and tokenized smoke batch with correct masks, sufficient sequence budgets and no split leakage.

### Phase 15 — Confidence measurement and calibration baseline

**Status: planned.**

Implement the separate fixed confidence probe and source-based scoring protocol described in the experiment plan. Establish raw confidence, correctness/support judgments, Brier score, reliability diagrams and risk–coverage measurements before training. Reserve calibration data for later fitting.

**Acceptance:** Repeatable baseline diagnostics and checkpoint-evaluation schedule. No arbitrary confidence targets, production confidence field or assumption that higher confidence is better.

### Phase 16 — Evidence-based LoRA and QLoRA training

**Status: planned.**

Run a smoke test, then matched independent LoRA and QLoRA tracks using the combined evidence dataset. Evaluate all preceding behaviors and confidence at scheduled checkpoints. Select on validation results and preserve E-L/E-Q immutably.

**Acceptance:** Restorable evidence-only adapters, lineage/config/data hashes, checkpoint curves, resource costs and comparison with base + RAG, including regressions.

### Phase 17 — Branch checkpoints and train domain knowledge

**Status: planned.**

Copy each selected evidence adapter and continue domain question–answer SFT without retrieved context, preserving originals. Reset stage-two optimizer/scheduler state. Monitor retained evidence skills, abstention and confidence throughout. Evidence replay is a separately labeled remedy if validation shows forgetting.

**Acceptance:** ED-L/ED-Q artifacts with parent lineage and evidence-versus-domain checkpoint comparisons. Raw-text continued pretraining remains outside this initial recipe.

### Phase 18 — Final system comparison and calibrated abstention

**Status: planned.**

Compare base, base + RAG, evidence-only tuned + RAG, evidence-and-domain tuned without retrieval, and the same domain model + RAG. Fit any confidence calibration and thresholds on calibration data after checkpoint selection; freeze decisions before final testing.

**Acceptance:** Held-out results for correctness, support, response validity, abstention, raw/calibrated confidence, matched-coverage accuracy, latency and memory, with counts and grouped uncertainty.

### Phase 19 — Export, deployment verification, and recommendation

**Status: planned.**

Export selected artifacts and verify tokenizer/template/adapter compatibility at deployed precision. Repeat acceptance diagnostics after conversion. Publish the evidence, costs, limitations and recommended configuration; do not change production defaults solely on confidence or JSON improvements.

**Acceptance:** Reproducible artifact references and final report. Model weights stay outside Git; training completion is distinct from deployment and verified production behavior.

### Phase 20 — Document updates and lifecycle (design discussion required)

**Status: planned; discuss the update flow before implementation.**

Scope: updating an existing source document must coordinate its PostgreSQL parents,
Qdrant child chunks, and both dense and sparse vectors. Discuss changed/removed
sections, revision identity, stale records, and consistency across both stores.
Also decide how chunking or embedding-configuration changes should be handled.

Do not select an update algorithm, deletion order, incremental skip policy, repair
mechanism, publication strategy, or retry/backfill workflow in this phase description.
Those choices and the detailed acceptance criteria will be agreed during the design
conversation. The initial-ingestion path currently rejects changed input.

## 13. Testing and Code Quality

- Use Python type hints.
- Use Pydantic v2 for validation.
- Configure Ruff.
- Use pytest for unit and integration tests.
- Mock external HTTP and LLM calls in unit tests.
- Test failed downloads and incomplete files.
- Test short and oversized Markdown sections.
- Test per-document chunker parent resolution, non-null parent IDs, matching parent/child revisions, and deterministic chunking from unchanged local sources.
- Test PostgreSQL parent round trips, preserved Markdown rendering metadata, batched ID lookups, schema migrations, and ingestion-state persistence.
- Verify parent lookup after restarting the application without local source reconstruction or loading the complete parent corpus.
- Test repeated headings, code-fence heading lookalikes, source ranges, and complete embedding-input token limits.
- Test hashing and deterministic identifiers.
- Test that repeated identical input encodes both vectors without duplicate IDs, and changed input is rejected until Phase 20.
- Test failed parent transactions, interrupted initial child writes, and completion only after both stores are consistent. Update/cleanup tests will follow the Phase 20 design.
- Test Qdrant retrieval using an isolated test collection.
- Test fresh collection creation with both vector spaces, complete dual-vector coverage, parent references, restart persistence, and rejection of unsupported sparse configuration changes.
- Test document/query lexical preprocessing parity, stable term indices, identifier aliases and exact payload matching, case/punctuation/digit handling, long tokens, nonempty child vectors, invalid indices/weights, and empty lexical questions.
- Test filtered dense/sparse prefetch limits, RRF deduplication and fused limits, sparse-only relevant hits, unavailable branch diagnostics, and explicit branch-error handling.
- Use an isolated PostgreSQL test database/schema for integration tests; keep unit tests independent of running databases.
- Test Top-3 child semantics, one batched PostgreSQL parent fetch, preserved ranking, parent deduplication, missing/mismatched-parent fallback, explicit PostgreSQL outage handling, context budgeting, and citation provenance.
- Test candidate-pool limits, reranker ordering and tie-breaking, reranker input limits, model-load reuse, and explicit degraded behavior when reranking fails.
- Add structured logs for ingestion and retrieval operations.
- Never commit API keys or other secrets.

## 14. Out of Scope

Do not implement:

- Multiple Qdrant collections for experiments
- Fixed-size chunking strategy
- Chunk-size comparison experiments
- Overlap comparison experiments
- Top-K comparison experiments
- LangGraph
- AI agents
- Query rewriting and learned sparse models such as SPLADE
- A separate lexical search service or full-text BM25 engine
- Frontend
- Conversation memory
- Authentication
- Kubernetes
- Cloud deployment
- Background ingestion jobs

## 15. Definition of Done

The project is complete when:

1. Ten OWASP Markdown files can be downloaded directly from GitHub.
2. Files are saved under `data/owasp/`.
3. Combined Markdown-aware parent–child chunking works with the selected configuration and produces bounded per-document parents and children.
4. Initial ingestion generates and stores dense and BM25 sparse vectors together for every searchable child.
5. PostgreSQL durably stores parents and ingestion state; one Qdrant collection stores both child vector representations with versioned sparse configuration and IDF enabled. Parents can be fetched by ID after restart without rebuilding them from local sources or retaining the corpus in memory.
6. Every child point contains a valid parent ID, document ID, title, filename, source metadata, and hashes.
7. Repeated identical ingestion writes both vectors on deterministic IDs without duplicates; partial writes are never marked complete. Changed-document replacement and cleanup belong to the separately discussed Phase 20.
8. `/search` prefetches up to 20 dense and 20 BM25 child hits, fuses to up to 20 unique candidates with RRF, reranks them with the cross-encoder, and returns the relevant Top-3 children with correctly labeled scores, retrieval mode, and parent IDs. Code/keyword and semantic retrieval are validated separately.
9. `/ask` deduplicates parent IDs, batch-fetches matching parents from PostgreSQL in retrieval rank order, and generates grounded answers with traceable citations within the generation model's context budget. Missing or mismatched parents use child-text fallback; database outages are reported explicitly.
10. Retrieval evaluation and tests run successfully.
11. The README contains installation, usage, architecture, and evaluation instructions.

## 16. Instructions for Codex

Implement this project incrementally, starting with Phase 1.

Before writing code, inspect the existing project structure and prepare a concise implementation checklist.

Follow the specified architecture and configuration. Do not introduce extra chunking strategies, collections, evaluation experiments, or agent frameworks.

After each phase:

- Run relevant tests.
- Run Ruff.
- Verify acceptance criteria.
- Summarize changes and technical decisions.
- Identify unresolved issues.

Use simple, readable, maintainable Python code. Prefer established libraries and explicit behavior over excessive abstraction.

The priority is to understand and implement the complete RAG pipeline while keeping the project small and suitable for local development.
