# Reranker experiment plan

## Hypotheses

- Scoring the child body alone may reduce the influence of topical document
  titles and section headings on questions that ask for concrete controls.
- MiniLM L-12 may rank those controls more accurately than MiniLM L-6.
- Fusing the original hybrid rank with the cross-encoder rank may retain
  evidence that full replacement demotes, including exact-code hits.

## Fixed benchmark

Use the archived version 2.0 run and its exact, ordered hybrid candidate IDs.
Rebuild the 168 child chunks from the pinned OWASP sources and production
tokenizer. Check the dataset and chunking hashes, question identity, and candidate
IDs before scoring. Replay against the archived pools to avoid Qdrant server tie
variation. Score the same first three positions with the existing section metrics.

## Configurations

1. Use archived hybrid RRF as the comparator and rerun the current L-6 with
   document title, heading path, and body. Reproduce the archived Top-3 ranks.
2. Score the body alone with L-6. Score both input formats with L-12. Preserve
   original hybrid order when cross-encoder scores tie.
3. For each model's title-and-heading variant, add equal-weight reciprocal-rank
   fusion of the original hybrid order and the full cross-encoder order. For
   1-based ranks, use `1/(60 + hybrid_rank) + 1/(60 + cross_encoder_rank)`.
   Preserve original hybrid order on ties. Use the existing scores for this test.

Use the production pair token limits and CPU inference policy. Capture the full
model scores in input order, Top-3 IDs, model and library identities, and mean
scoring time after the first question. Report any failed requests separately.

## Decision rule

Use nDCG@3 as the primary measure. A candidate warrants held-out testing only if
it improves nDCG@3, matches or improves the other four Top-3 means, and preserves
every exact-code hit from hybrid RRF. Report both aggregate and per-question
deltas. The 20 benchmark questions are development data. A result on them would
need held-out evidence before a production change.

Commit the experiment code and tests, then commit the measured report and
evaluation documentation. [Archived baseline and diagnosis](../evaluation/retrieval-report.md)
