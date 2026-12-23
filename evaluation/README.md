# Reproducible local evaluation

`questions.json` version 2.0 contains 20 hand-authored questions. Six are semantic
paraphrases, five ask for exact LLM codes, five use keywords, and four have no
answer in the corpus. Version 2.0 grades 25 source sections across the 16 answerable
questions. Six questions have more than one labeled section. The dataset pins the
original files by SHA-256 and records the expected facts, exact relative Markdown
heading paths, and source excerpts. It uses all ten of the OWASP GenAI Security
Project's 2026 documents under CC BY-SA 4.0. The relevance judgments come from
source review for this project. [Latest retrieval report](retrieval-report.md)

The default `evaluate` command uses `questions-all.json`, a combined 60-question
dataset containing the original, held-out draft, and synthetic supplemental
batches. Use the individual paths with `--dataset` to evaluate one batch. The
combined run mixes development and held-out questions, so its aggregate is useful
for broader coverage but must not be used as held-out evidence for tuning decisions.

## Commands

Run from the repository root with the existing `.env`. Answer evaluation also
requires the configured Ollama model.

```sh
uv sync
uv run security-rag download
uv run security-rag evaluate --validate-only
# Initial setup only, if not already indexed:
docker compose up -d postgres qdrant
uv run security-rag migrate
uv run security-rag ingest
# Uses the existing indexed corpus; writes no PostgreSQL or Qdrant records:
uv run security-rag evaluate --output evaluation/results/retrieval-v2.json
# Also evaluates the same production Ask use case used by POST /ask:
uv run security-rag evaluate --answers --output evaluation/results/full-v2.json
uv run pytest -q tests/test_retrieval_metrics.py tests/test_evaluation.py
uv run pytest -q
uv run ruff check .
```

Start your existing Ollama container before `--answers`, or use the optional
Compose service as described in the main README. Models load lazily and may fetch
missing artifacts. For a populated Hugging Face cache, `HF_HUB_OFFLINE=1` avoids
Hub checks; it fails if required files are unavailable. No LLM model is pulled.
Use a different output filename to retain earlier runs. The command atomically
checkpoints raw JSON after every question. Git ignores `evaluation/results/`.
A nonzero exit signals an evaluation failure. Inspect the error types in any
partial report. Error strings are excluded to avoid leaking
connection details. The evaluator checks completed ingestion, index coverage,
chunking/sparse configuration, and indexed source hashes before comparing results.
Run while ingestion and API traffic are stopped for meaningful timing comparisons.

To measure ingestion stages, stop serving and evaluation, then repeat unchanged
initial ingestion (same deterministic IDs, both vectors regenerated):

```sh
mkdir -p evaluation/results
uv run security-rag ingest > evaluation/results/ingestion.json
```

This report supplies `embedding_seconds`, `sparse_seconds`,
`parent_persistence_seconds`, and `indexing_seconds` per document. It measures
encoding and persistence stages; it is not a complete ingestion wall-time profile.
Changed sources/configurations are rejected by the existing initial-ingestion flow.

## Retrieval metrics and timings

All variants use identical unfiltered questions and the same completed collection.
Dense-only and BM25-only each retrieve at most 20 children. Server-side hybrid RRF
prefetches 20 per branch and retains at most 20. The reranked variant scores that
same hybrid pool, preserving original order on score ties, then selects three.
There are no extra collections, Top-K sweeps, or changed chunking parameters.

A relevant unit is a labeled `(filename, heading path)` section, including its
subsections. Matching uses exact heading components. Grade `2` means direct
evidence, grade `1` means supporting evidence, and an unmatched child has grade
`0`. Binary metrics count either positive grade as relevant. Legacy labels with
no `grade` field receive `1`.

| Metric | Per-question calculation |
| --- | --- |
| Recall@3 | Distinct labeled sections found in the first three results divided by all labeled sections for the question. |
| Precision@3 | Ranks in the first three results that introduce at least one new labeled section, divided by three. |
| Hit Rate@3 | `1` if any of the first three results matches a labeled section, otherwise `0`. |
| MRR@3 | Reciprocal of the first relevant rank (`1`, `1/2`, or `1/3`), or `0` for a miss. MRR is the mean across questions. |
| nDCG@3 | Sum of `(2^grade − 1) / log₂(rank + 1)` across the first three ranks, divided by the gain of the best three grades among all labeled sections. |

The evaluator keeps the original ranks. A repeated section occupies its result
position and earns zero additional precision or nDCG credit. If a custom dataset
has overlapping section labels, a result can cover multiple labels for recall.
That rank earns one precision credit and uses the highest newly matched grade
for nDCG. Unfilled result positions contribute zero. For example, a relevant
section at rank two with a second relevant section missing scores `0.5` recall,
`1/3` precision, `1` for the hit indicator, and `0.5` reciprocal rank. Its nDCG
depends on the two relevance grades. [Microsoft Research on MRR](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr-2008-179.pdf#page=5) · [Stanford on ranked retrieval metrics](https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-of-ranked-retrieval-results-1.html)

Candidate recall measures section coverage in the retained pool of up to 20.
Exact-code hit@3 requires a relevant section and the complete canonical code in
its indexed lexical input. Its mean covers the five exact-code questions.

The report takes the arithmetic mean of per-question scores for each variant.
The four unsupported questions have `null` relevance scores and are evaluated
for abstention with `--answers`. Dependency errors appear in `errors` and are
excluded from the means. `questions` counts successful retrieval runs, and
`scored_questions` counts successful runs with relevance judgments. Each row
records candidate IDs, final children, scores, source paths, and evidence grades.
Each of the five Top-3 metrics has a deterministic fixture dataset that exercises
the same scorer. [Metric fixtures](../tests/fixtures/retrieval_metrics)

Timings use sequential wall-clock milliseconds. Encoding is shared by all four
variants and charged to each pipeline total. Each baseline currently encodes both
query representations; timings measure retrieval ablations, not independently
optimized dense-only or BM25-only applications. Hybrid server time includes both
prefetches and fusion; it cannot isolate server-side fusion cost. Reranking is timed
separately. Setup time is separate; the first question includes lazy model loading.
Later questions benefit from warmed models and caches. No p95/throughput or stable
performance claim follows from a single 20-question run.

## Reranker comparisons on frozen candidates

With the OWASP documents, BGE tokenizer, and both MiniLM models cached locally,
run the same reranker comparison on the archived v2.0 hybrid candidate pools.

```sh
HF_HUB_OFFLINE=1 uv run security-rag evaluate-reranker-benchmark
```

The command validates the source and chunking revisions, rebuilds the exact
children, and scores the archived candidate order without querying the stores.
It compares MiniLM L-6 and L-12 with two input formats and tests rank fusion with
the archived hybrid order. [Results and raw scores](retrieval-report.md#frozen-pool-experiment)

## Answer review

`--answers` calls the production `Ask.run` use case with real retrieval, batched
PostgreSQL parent resolution, budget enforcement, and local Ollama generation.
It does not exercise HTTP validation/transport; the existing API tests cover that
boundary. Answers, cited source metadata, exact generation context, latency,
expected facts, and expected abstention are saved per question.

Status agreement and negative-case abstention are automatic checks. An answered
response has passed the production citation-label/provenance checks. This does
not establish that each claim follows from its citation or is factually correct.
Dependency errors are reported separately from abstention and never count as a
correct refusal. Inspect answer coverage and successful request counts as well as
status accuracy.

For every successful response, review the saved context and original source text,
and fill the row's `review` fields with booleans and explanatory notes:

- `correctness`: the response satisfies the expected facts without material errors
  or invented details. For negative cases it refuses the unsupported request.
- `citation_support`: every material factual claim is supported by its cited
  context, with no misleading attribution; use `null` for an abstention with no
  claims or citations.
- `context_sufficient`: the selected context contains enough evidence to answer
  the question. This separates retrieval/budget failures from generation failures.

Record the reviewer and date when publishing reviewed results. Pending fields are
not passes. Small local models and conservative byte-based token estimation may
cause abstention despite relevant retrieval, omit context, or produce invalid
structured output. Report those outcomes rather than tuning the benchmark away.

## Limitations

Twenty authored questions provide a development baseline. They do not establish
production accuracy or statistical significance. Section labels may credit a child
that lacks the particular fact needed for the answer; semantic answer review catches
this distinction. Other sections may also support an answer: treat unlabelled valid
hits as a reason to independently review labels and version the dataset. Freeze
labels before comparisons and keep separate held-out questions before tuning.
The local source hashes intentionally reject drift; review and version labels when
updating the corpus. Model names and package versions are recorded, but mutable
model tags and remote artifact changes can still affect reproducibility. Generation
is stochastic even with temperature zero. This suite is not adversarial security
validation and does not establish that retrieved text is safe to follow.

After reviewing a report, recalculate its summary without rerunning models:

```sh
uv run python - <<'PY'
import json
from pathlib import Path
from security_rag.evaluation.runner import summarize

path = Path("evaluation/results/full.reviewed.json")
report = json.loads(path.read_text())
report["summary"] = summarize(report["rows"])
path.write_text(json.dumps(report, indent=2) + "\n")
PY
```

Review pass rates always include their reviewed counts and exclude pending fields.
`status_agreement_all_requests` counts errors as unsuccessful requests; the
status agreement on successful requests is conditional on receiving a response.
The answerable-response and negative-case abstention rates count errors as failures. A manual
source-based assistant review must be identified as such and must not be described
as independent human adjudication.

The dataset is an adaptation of the OWASP documents and is distributed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The original
[OWASP GenAI Security Project source directory](https://github.com/GenAI-Security-Project/GenAI-LLM-Top10/tree/main/2026/final)
contains the unmodified documents. Changes consist of questions, selected excerpts,
relevance labels, expected answer facts, and source hashes.

## Historical baseline — 2026-12-11

The first complete run used dataset 1.0, the existing 168-child index, local `qwen2.5:3b`,
4,096 context tokens and a 512-token output budget. All 20 questions ran through
all four retrieval variants without retrieval errors. Retrieval relevance averages
use 16 answerable questions; exact-code hit rate uses five code questions.

| Variant | Candidate recall@20 | Recall@3 | MRR@3 | Exact-code hit@3 |
|---|---:|---:|---:|---:|
| Dense | 0.9375 | 0.7500 | 0.6563 | 0.60 |
| BM25 | 0.8125 | 0.6875 | 0.6146 | 0.60 |
| Hybrid RRF | 0.9375 | 0.7500 | 0.7083 | 0.80 |
| Hybrid + reranker | 0.9375 | 0.6250 | 0.5625 | 0.60 |

Mean measured pipeline times were approximately 66 ms, 36 ms, 38 ms and 850 ms,
respectively. These include the shared dual-query encoding cost and first-use
loading described above. The reranker stage alone averaged 812 ms. This small
baseline provides no evidence that the current reranker improves relevance.

`Ask.run` completed 12 requests and raised `GenerationUnavailable` for eight.
All four negative cases abstained appropriately. Eight answerable questions produced
answers; a source-based assistant review passed four for correctness and citation
support and failed four (q05, q10, q11 and q13). That is four supported correct
answers out of 16 answerable requests, including generation failures in the request
denominator. Review is an assistant assessment, not independent human adjudication.
Two failed answers lacked the requested mitigation context; two had sufficient
context but misstated or conflated source claims. Citation-label validation passed
all returned answers and therefore did not detect these semantic errors.

Full local records are `evaluation/results/full.json` and
`evaluation/results/full.reviewed.json`, with the review notes in
`evaluation/results/reviews.json`. Generated reports are deliberately ignored by
Git. The evaluation command exits nonzero for the eight generation failures;
this is a measured baseline finding, not a passing answer-quality gate. Do not
infer a specific generation failure cause from the exception type alone.

The next work should investigate generation failures, context sufficiency, and
reranking relevance against this frozen baseline before tuning or adding features.

A subsequent unchanged ingestion run completed all ten documents without failures.
Summed measured stages were 12.213 s for dense embeddings, 0.037 s for sparse
encoding, 0.159 s for parent persistence, and 0.555 s for Qdrant indexing. These
stage sums exclude setup, chunking and other uninstrumented work. The per-document
records are saved locally in `evaluation/results/ingestion.json`.

A final retrieval-only verification after unchanged ingestion reproduced the dense,
BM25 and reranked relevance metrics. Hybrid Recall@3 was 0.6875 and MRR@3 was
0.6875 on the repeat (compared with 0.7500 and 0.7083 in the full run). On q04,
two candidates had the same RRF score of 0.33333334 at the Top-3 boundary, and the
server returned a different third child after upserts. The suite preserves server
ranking rather than silently changing production tie behavior. Exact repeatability
therefore requires attention to server tie ordering as well as pinned source and
model configuration. The repeat is saved in `evaluation/results/retrieval-final.json`.

## Isolated API-key rotation reranker check

`api-key-rotation.json` tests the article example independently of the OWASP index:

```sh
uv run security-rag evaluate-reranker
# After both model caches are populated, avoid Hugging Face network checks:
HF_HUB_OFFLINE=1 uv run security-rag evaluate-reranker
```

This scores the definition, regular-rotation recommendation, overlapping-key
procedure, and quoted immediate-revocation decoy with FastEmbed's
`Xenova/ms-marco-MiniLM-L-6-v2` and `Xenova/ms-marco-MiniLM-L-12-v2`.
It tests both the full question and the shorter query quoted in the comment.
The definition, recommendation and procedure are explicitly synthetic reconstructions:
the commenter supplied summaries rather than their exact passage texts. Consequently,
this is not a reproduction of their reported -3.76 and -7.37 scores. Edit the fixture
with the original passages to test that claim; keep the resulting dataset hash.
Do not tune wording until the procedure wins and then present it as validation.

The expected best passage introduces the replacement key before retiring the old
one. This assumes the provider permits overlapping valid keys and services can
switch credentials safely. Immediate revocation does not satisfy the continuity
constraint. These are relevance labels for this example, not universal operational
instructions for every API provider.

The probe uses raw query/passage pairs, without production document prefixes,
retrieval, embeddings, PostgreSQL, Qdrant or generation. It writes no corpus records
and does not change the frozen 20-question OWASP benchmark. Missing model artifacts
may be downloaded on first use; no Ollama model is needed. The report at
`evaluation/results/api-key-rotation.json` contains exact passage texts, query
variants, fixture hash, library versions, ranks, raw scores, timing and procedure
margin over the best decoy. Initial timings include model loading. Model scores
are relevance signals, not probabilities, answer correctness checks, or
cross-model calibrated values.

`top_1_correct` reports rank under the declared input-order tie break;
`procedure_strictly_beats_all_decoys` additionally rejects ties. A poor ranking is
an evaluation finding and exits successfully; model/input errors are recorded and
cause a nonzero exit. No assertion requires an actual reranker to prefer the
procedure. Unit tests use fixed scores only to verify that ranking failures and
ties are reported honestly; actual model rankings are measured by the command.

### Measured API-key example — 2026-12-11

With the committed reconstructed texts, FastEmbed 0.9.0, ONNX Runtime 1.31.0,
and tokenizers 0.23.3, the full question produced:

| Passage | MiniLM L-6 score | MiniLM L-12 score |
|---|---:|---:|
| Regular-rotation recommendation | 3.1679 | 3.3621 |
| Overlapping-key procedure | 2.8451 | 2.3977 |
| API-key definition | -3.4014 | -4.5322 |
| Immediate-revocation decoy | -7.3696 | -8.9373 |

Both models returned that order for both query variants. The procedure ranked
second in all four runs (MRR 0.5; Top-1 correctness false). The generic
recommendation outranked the passage that satisfies the continuity constraint.
The quoted immediate-revocation decoy ranked last, so this reconstruction does
not reproduce the commenter's exact ordering or reported scores. Full original
passage text is needed to verify that narrower claim. This result is a concrete
counterexample to assuming that reranking necessarily promotes the actionable
procedure; it is not evidence that these rerankers always fail on key rotation.

## Supplemental synthetic batch

`questions-synthetic-supplement.json` version `synthetic-supplement-1.0` adds
20 assistant-authored questions: six semantic, five exact-code, five keyword,
and four insufficient-evidence cases. The 16 answerable questions cover all ten
source documents. Read [questions with evidence](synthetic-question-review.md).
The original benchmark and held-out draft are unchanged.

The existing validator verifies source hashes, schema, exact heading paths, and
quote presence. The new questions have no exact text duplicates against either
existing batch. This does not establish semantic uniqueness, complete relevance
labels, or correctness of expected facts. No independent judge or human has
adjudicated this batch, and it has not been evaluated against the running system.
Questions can share source sections with earlier batches, so do not treat them as
independent unseen topics or claim generalization to a different corpus.

```sh
uv run security-rag evaluate --dataset evaluation/questions-synthetic-supplement.json --validate-only
uv run security-rag evaluate --dataset evaluation/questions-synthetic-supplement.json --output evaluation/results/synthetic-supplement.json
```

### Proposed automated adjudication workflow

This workflow is a recommendation, not an implemented judge pipeline:

1. Keep generated questions and expected facts tied to exact source evidence.
   Validate hashes and quotes before any evaluation.
2. Have a separate judge model assess ambiguity, answerability, fact support,
   and missing relevant sections against the full pinned corpus. Hide model
   rankings and configuration names from the judge. Generation and adjudication
   with the same model can share errors; record judge identity and rubric.
3. For uncertain or disputed labels, retain an explicit unresolved state and
   report their count. Exclude them from the primary comparison until resolved;
   report coverage so exclusion cannot silently inflate scores. A missing label
   is not proof that a retrieved passage is irrelevant.
4. Freeze accepted labels and dataset hashes before comparing configurations.
   Keep development and held-out results separate; once used to tune a setting,
   a batch is development data for subsequent decisions.
5. Score retrieval with the existing deterministic metrics. Judge generated
   answers separately for expected-fact coverage, citation support, and context
   sufficiency. Count model errors separately from correct abstentions.
6. Report per-question and category results alongside aggregate scores and
   uncertainty. Paraphrases of one source fact are correlated; more synthetic
   wording alone does not provide equivalent independent evidence.

Label resulting judgments as automated or assistant-reviewed, not human-validated.
Synthetic cases improve controlled coverage but cannot establish real user query
coverage or eliminate shared generator/judge bias. The four negative cases here
ask for unavailable private operational facts; they do not cover every form of
unanswerability, false premise, or adversarial input.

## Planned fine-tuning and confidence comparison

See the [evidence-first experiment plan](../specs/fine-tuning-experiment-plan.md)
for LoRA/QLoRA checkpoint lineage, evidence versus domain tuning, confidence
calibration, abstention definitions, and the comparison matrix. These are planned
extensions, not currently implemented evaluator features.

Keep all existing evaluation batches out of training. `questions-all.json` combines
batches and must not be used to erase development/held-out separation. Existing
held-out labels are drafts: source validation on 2026-12-17 failed at `h09`.
Resolve that evidence reference and validate every batch before experiments;
passing unit tests does not establish that draft judgments are finalized.
