## LLM00:2026 Release and Ranking Methodology

### Description

The 2026 OWASP Top 10 describes security risks in applications that use a large language model. The project combined practitioner judgment with an analysis of publicly documented incidents.

### Incident Corpus and Ranking

#### Incident Corpus

OWASP assembled 7,714 incidents from public vulnerability databases and an AI-harm database. Its classifiers categorized the 6,639 incidents with enough detail to classify. [PDF p. 5]

#### Ranking Weights

The final ranking weighted the community vote at 75% and the incident data at 25%. OWASP retained the consensus basis of the list and used the incident analysis to adjust the relative positions. [PDF p. 5]

### What's New in 2026

Excessive Agency rose from sixth to third, Unbounded Consumption from tenth to sixth, and Improper Output Handling moved from fifth to tenth. Prompt Injection and Sensitive Information Disclosure retained the first two positions. System Prompt Leakage was broadened and renamed Hidden Context Exposure. [PDF pp. 6–7]

### Scope of the LLM and Agentic Lists

The LLM Top 10 addresses the model as a component of an application. When a system can act through tools, carry memory between sessions, or initiate downstream actions, the report directs practitioners to use the Agentic Top 10 alongside the LLM Top 10. [PDF p. 7]

### References

Adapted from the OWASP GenAI Security Project / OWASP Foundation, [OWASP Top 10 for LLM Applications 2026](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/), pp. 5–8. Prose condensed for this corpus. Licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
