# Top-3 retrieval evaluation · 2026-12-15

Both runs used the existing 168-child PostgreSQL and Qdrant corpus, the BGE
`BAAI/bge-small-en-v1.5` encoder, and the `Xenova/ms-marco-MiniLM-L-6-v2`
reranker. Each variant completed all 20 questions with zero retrieval errors.
Top-3 scores average the 16 answerable questions. Exact-code hits average five
questions. These runs measured retrieval only. The repository includes the exact
version 2.0 run with all per-question results and candidate IDs.
[Scoring rules](README.md#retrieval-metrics-and-timings) ·
[Archived v2.0 JSON](reports/retrieval-v2-2026-12-15.json)

## Graded judgments · Version 2.0

Version 2.0 retains all 20 prompts and adds nine evidence sections, for 25
judgments across 16 answerable questions. Six questions have multiple judgments.
For example, `q02` gives direct credit to passages on authorizing retrieval and
supporting credit to additional vector-store protections. [Dataset](questions.json)

| Variant | Candidate Recall@20 | Recall@3 | Precision@3 | Hit Rate@3 | MRR@3 | nDCG@3 | Exact-code hit@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 0.9010 | 0.6302 | 0.2708 | 0.8125 | 0.6875 | 0.6287 | 0.80 |
| BM25 | 0.8125 | 0.6719 | 0.2917 | 0.7500 | 0.6563 | 0.6217 | 0.80 |
| Hybrid RRF | 0.9167 | 0.7240 | 0.3125 | 0.8750 | 0.7604 | 0.6966 | 1.00 |
| Hybrid + reranker | 0.9167 | 0.6563 | 0.2917 | 0.7500 | 0.6563 | 0.6029 | 0.80 |

Hybrid RRF led all five metrics in this run. Reranking improved nDCG@3 on `q03`
from 0.5563 to 0.9073 and moved `q10`'s labeled section out of the top three.
Across all labeled questions, reranking lowered nDCG@3 by 0.0937
and reduced hits from 14 to 12 with the same candidate pools. The reranker stage
averaged 843 ms in this run. The metrics reflect the authored section judgments
on this development set.

## Original judgments · Version 1.0

The original dataset labels one section for each answerable question. Recall@3
and Hit Rate@3 therefore share a value for every variant. This run uses the
current scorer with the original judgments and a binary relevance grade of 1.

| Variant | Candidate Recall@20 | Recall@3 | Precision@3 | Hit Rate@3 | MRR@3 | nDCG@3 | Exact-code hit@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 0.9375 | 0.7500 | 0.2500 | 0.7500 | 0.6563 | 0.6808 | 0.60 |
| BM25 | 0.8125 | 0.6875 | 0.2292 | 0.6875 | 0.6146 | 0.6332 | 0.60 |
| Hybrid RRF | 0.9375 | 0.7500 | 0.2500 | 0.7500 | 0.7083 | 0.7188 | 0.80 |
| Hybrid + reranker | 0.9375 | 0.6250 | 0.2083 | 0.6250 | 0.5625 | 0.5789 | 0.60 |

Compare retrieval variants within each run. The judgment changes affect the
denominators and credit, and the Qdrant hybrid Top-3 order differed for four
questions across these runs.

## Why full reranking lost evidence

For every query, the cross-encoder received the same ordered pool of up to 20
children returned by hybrid RRF. Rebuilding the children from the pinned source
and tokenizer reproduced all 20 reranked Top-3 lists and their scores. Candidate
recall was 0.9167 for both variants. The average loss came from the replacement
ranking. Of the 16 scored questions, reranking lowered nDCG on four, raised it on
three, and tied on nine.

| Question | Evidence moved by MiniLM L-6 | RRF rank → reranked rank | Change in nDCG@3 |
| --- | --- | ---: | ---: |
| `q02` | Foundational controls for protecting customer records | 3 → 9 | −0.2781 |
| `q06` | Concrete controls for model-generated database queries and browser output | 1 → 2 | −0.3691 |
| `q10` | LLM07 verification and action controls | 1 → 14 | −1.0000 |
| `q16` | Concrete examples of harm from interpreting control characters | 1 → 2 | −0.3410 |

In `q02`, generic injection and disclosure descriptions outranked the requested
retrieval controls. In `q10`, the LLM07 overview scored `0.5401` and the section
that specifies the controls scored `−5.6553`. The reranker kept a passage from
the right document but lost its only judged section and one exact-code hit.
In `q06` and `q16`, the same LLM10 description moved above the more detailed
evidence. The description includes related risks, while the labeled sections
supply the requested mitigations or consequences. These examples show where
the model over-ranked topical similarity on this benchmark.

Reranking helped `q03` by moving a second direct section about limiting mailbox
tools from rank 16 to 2. Two other cases illustrate the limits of the judgments
and candidate pool. For `q04`, both Top-3 lists include an unjudged LLM01 passage
about deterministic authorization, while the two judged LLM08 passages were
below the cutoff. For `q11`, the direct hard-spending-cap section was absent
from the candidate pool. The benchmark keeps the original judgments for comparison.

## Planned comparisons

The experiment will hold the candidate order and judgments fixed while varying
MiniLM size, passage formatting, and whether the model replaces or is combined
with the hybrid rank. A configuration must improve nDCG@3 and preserve the other
Top-3 metrics and every exact-code hit to warrant held-out testing.
[Experiment plan](../specs/reranker-experiment-plan.md)

## Reproduce the reports

```sh
uv run security-rag evaluate --validate-only
HF_HUB_OFFLINE=1 uv run security-rag evaluate --output evaluation/results/retrieval-v2.json
legacy_dataset=$(mktemp)
git show d8d7be0:evaluation/questions.json > "$legacy_dataset"
HF_HUB_OFFLINE=1 uv run security-rag evaluate --dataset "$legacy_dataset" \
  --output evaluation/results/retrieval-v1-five-metrics.json
```

The commands use cached model files and the existing index. The raw JSON reports
include all per-question rankings, judgments, scores, model versions, source
hashes, and timings. Their dataset hashes are
`597a5ffe3a6639dfdfa41ec9993df71de381288bdec3d80e2852effcca0f1bdc` for v2.0 and
`6dbdd33bb705c865dccf3bd840150f44915c028327af2f0f36a6d2fa4dc5994e` for v1.0.

Replay the archived hybrid pools with the installed L-6 and L-12 model caches.
The experiment uses the local OWASP files and BGE tokenizer.

```sh
HF_HUB_OFFLINE=1 uv run security-rag evaluate-reranker-benchmark
```

The command writes `evaluation/results/reranker-benchmark.json` and reports
model errors and failure to reproduce the archived L-6 ordering.
