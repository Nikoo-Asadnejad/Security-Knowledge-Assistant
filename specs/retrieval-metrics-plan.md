# Top-3 retrieval evaluation plan

Score the evidence returned by dense, BM25, hybrid RRF, and hybrid with reranking
through the existing `security-rag evaluate` command. Use the same retained
candidate pools and ranked child chunks across all five Top-3 metrics.

## Scoring contract

- Use a labeled source section as the evidence unit. A child matches by filename
  and heading-path prefix. Keep the original result positions and give repeated
  evidence no additional credit.
- Use a fixed cutoff of three. Missing result positions contribute zero. For
  binary metrics, every positive grade counts as relevant.
- Report per-question scores and macro averages across successful, labeled
  questions. Unsupported questions have `null` relevance scores and remain in
  the answer abstention evaluation. Dependency errors remain visible in counts.

## Commit sequence

1. **Plan.** Freeze this scoring contract and verification sequence.
2. **Recall@3.** Test partial coverage (one of two sections), repeated sections,
   and sections found only below the cutoff. Keep candidate-pool recall visible.
3. **Precision@3.** Test one relevant result in three, repeat matches, and short
   lists. Divide the number of ranks introducing new evidence by three.
4. **Hit Rate@3.** Test hits at the cutoff, misses, and the macro average with
   unsupported questions and failed variants.
5. **MRR@3.** Test first relevant evidence at ranks one, two, three, and outside
   the cutoff. Verify the mean of the per-question reciprocal ranks.
6. **nDCG@3.** Add validated direct (2) and supporting (1) relevance grades.
   Legacy binary labels receive grade 1. Test direct versus supporting order,
   missing judgments, duplicate evidence, and ideal DCG over all labels. Use
   exponential gain and logarithmic rank discount.
7. **Benchmark and reports.** Review multiple source sections for selected
   OWASP questions and version the judgments. Run focused tests, the full suite,
   lint, source-label validation, and all four retrieval variants. Save the raw
   local report and publish measured aggregates and scoring details in the docs.

Each metric gets a dedicated deterministic fixture dataset that exercises the
same scorer used by the corpus evaluation. Preserve the prior baseline for
historical comparison and identify which version produced each result.
