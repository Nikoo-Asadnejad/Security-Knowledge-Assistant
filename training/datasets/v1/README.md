# OWASP 2026 fine-tuning pilot

This English-language pilot follows the [fine-tuning experiment plan](../../../specs/fine-tuning-experiment-plan.md) for Qwen3-4B. It uses selected mappings and diagram facts from the 2026 report. The batch is scoped to these additions and does not measure coverage of all ten risk chapters.

| File | Use |
| --- | --- |
| [evidence/train.jsonl](evidence/train.jsonl) | Stage 1. 29 cited-answer and abstention conversations, including 5 abstention targets |
| [domain/train.jsonl](domain/train.jsonl) | Stage 2. 12 standalone no-context conversations |
| [master/train.jsonl](master/train.jsonl) | 41 labeled records with question families, expected facts, evidence conditions, and exact support |
| [sources.json](sources.json), [facts.jsonl](facts.jsonl), [splits.json](splits.json) | Pinned PDF and Markdown hashes, PDF pages and Markdown line ranges, and the frozen split assignments |
| [generation.json](generation.json), [review.json](review.json) | Authoring and runtime prompts, verification results, content hashes, and readiness gaps |

Both exports use three-turn `messages` records. The assistant message is serialized `GeneratedAnswer` JSON. Evidence prompts use the production rules and source-label format. Domain targets omit citations and retain their support in the master records. The report passages and figure labels were transcribed or condensed in Markdown. The assistant authored and source-reviewed the questions and targets, including one explicitly marked synthetic instruction perturbation.

The training group covers 12 source fact groups. Two groups are reserved for validation, one for calibration, and two for final test. Those groups have no exported question rows in this pilot. The ten original risk chapters and existing evaluation question families were excluded from training. The source and schema checks are complete for this batch. Independent review, the reserved evaluation datasets, and token length, chat template, and loss-mask checks with the pinned Qwen tokenizer and chosen backend remain open.

## Corpus files

The existing ten chapters have approximately 98–100% normalized token-sequence similarity with their PDF counterparts. The new files follow the corpus's heading style and add the report material beyond those chapters.

- [Release and ranking methodology](../../../data/owasp-supplement/2026/LLM00_Preface.md)
- [Framework coverage matrix and selected crosswalks](../../../data/owasp-supplement/2026/AppendixA_RelatedFrameworkMappings.md)
- [Threat-flow and application architecture diagrams in text](../../../data/owasp-supplement/2026/AppendixB_ArchitectureAndThreatModeling.md)

The current loader allowlists the ten files in `data/owasp`. A future ingestion change needs to register the three supplements as distinct local sources with their report citations and preserve the original document identities. The article and training files belong outside the retrieval corpus.

Source and adaptations licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). [OWASP Top 10 for LLM Applications 2026](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/)
