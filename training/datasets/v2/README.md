# OWASP 2026 scenario and example training set

Version 2 covers every numbered **Common Examples of Risk** and **Example Attack Scenarios** item in the ten chapters of the OWASP 2026 PDF. Each of the 72 examples and 64 scenarios has a defensive risk account, a mitigation grounded in the report, and one question used in both training stages. The 41 conversations from [v1](../v1/README.md) are included for a standalone training export. Use only one dataset version per run.

| Export | New conversations | Total |
| --- | ---: | ---: |
| [Evidence answering](evidence/train.jsonl) | 136 | 165 |
| [No-context domain Q&A](domain/train.jsonl) | 136 | 148 |

The exports use three-turn `messages` records with an assistant `GeneratedAnswer` JSON object. Evidence rows cite the case and mitigation passages. Domain rows keep provenance in the master records. The new evidence passages are defensive paraphrases of the report. The assistant reviewed the synthetic labels against the cited source.

| File | Contents |
| --- | --- |
| [coverage.jsonl](coverage.jsonl) | All 136 numbered items with PDF pages, Markdown lines, mitigation sources, and paired row IDs |
| [master/train.jsonl](master/train.jsonl) | 313 examples with source and question-family metadata |
| [sources.json](sources.json), [facts.jsonl](facts.jsonl), [splits.json](splits.json) | Pinned sources, fact inventory, and split ownership |
| [generation.json](generation.json), [review.json](review.json) | Authoring and runtime prompts, static checks, overlap audit, and file hashes |

## Evaluation

The existing OWASP evaluation batches are regression checks for v2. The audit found direct source or mitigation span overlap for 100 of the new cases. New training questions were written from the report. The audit found zero exact normalized matches to existing evaluation questions.

The v1 supplemental reservations retain their split assignments. Before using v2 for an experiment, prepare source-disjoint validation, calibration, and test questions, then pin the Qwen3-4B tokenizer and verify token lengths, chat formatting, and loss masks. The [fine-tuning experiment plan](../../../specs/fine-tuning-experiment-plan.md) describes the two training stages.

The case descriptions and mitigations are adapted from the OWASP GenAI Security Project / OWASP Foundation report under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). [OWASP Top 10 for LLM Applications 2026](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/)
