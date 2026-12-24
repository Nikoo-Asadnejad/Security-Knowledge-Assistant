## AppendixA:2026 Related Framework Mappings

### Description

Appendix A consolidates OWASP's crosswalk from the ten LLM risks to nine external frameworks. The following coverage matrix and selected elements retain the report's classifications and version pins. See the report for the full mappings and their rationales.

### Reading the Crosswalk

The coverage matrix distinguishes primary mappings, supporting mappings, and cases with no applicable mapping. Primary mappings capture a central aspect of the risk or its defense. Supporting mappings capture adjacent concerns. [PDF p. 58]

### Coverage Matrix

The source uses ● for primary, ○ for supporting, and — for no applicable mapping. The NIST profile and the NIST AI RMF are separate columns. [PDF pp. 58–59]

| Risk | ASI | DSGAI | ATLAS | ATT&CK | CWE | NIST AI 600-1 | NIST AI RMF | AICM | AIVSS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LLM01 | ● | ● | ● | ● | ● | ● | ○ | ● | ● |
| LLM02 | ● | ● | ● | ● | ● | ● | ○ | ● | — |
| LLM03 | ● | ● | ● | ● | ● | ● | ○ | ● | ● |
| LLM04 | ● | ● | ● | ● | ● | ● | ● | ● | ○ |
| LLM05 | ● | ● | ● | ○ | ● | ● | ○ | ● | ○ |
| LLM06 | ● | ● | ● | ● | ● | ● | ○ | ● | ○ |
| LLM07 | ● | ● | ● | ○ | ● | ● | ● | ● | ● |
| LLM08 | ● | ○ | ● | ○ | ● | ● | ○ | ● | ○ |
| LLM09 | ● | ● | ● | ○ | ● | ● | ○ | ● | ○ |
| LLM10 | ● | ● | ● | ● | ● | ● | — | ● | ○ |

### Selected Mappings by Risk

#### LLM01:2026 Prompt Injection

- Primary ASI mapping: ASI01 Agent Goal Hijack. [PDF p. 59]
- Primary CWE mapping: CWE-1427 Improper Neutralization of Input Used for LLM Prompting. [PDF p. 78]

#### LLM02:2026 Sensitive Information Disclosure

- Primary DSGAI mapping: DSGAI01 Sensitive Data Leakage. [PDF p. 64]
- Primary CWE mappings include CWE-200 Exposure of Sensitive Information to an Unauthorized Actor, CWE-359 Exposure of Private Personal Information, and CWE-532 Insertion of Sensitive Information into Log File. [PDF pp. 78–79]

#### LLM03:2026 Excessive Agency

- Primary ASI mappings include ASI02 Tool Misuse & Exploitation and ASI03 Identity & Privilege Abuse. [PDF p. 60]
- Primary CWE mappings include CWE-285 Improper Authorization and CWE-732 Incorrect Permission Assignment for Critical Resource. [PDF p. 79]

#### LLM04:2026 Supply Chain

- Primary NIST AI RMF mappings: GOVERN 6 (third-party and supply-chain policy), MAP 4 (map risks across components), and MANAGE 3 (manage third-party risks). [PDF p. 90]
- Primary AICM domains: STA Supply Chain Management, Transparency, and Accountability and MDS Model Development Security. [PDF p. 95]

#### LLM05:2026 Data and Model Poisoning

- Primary NIST AI 600-1 categories: Information Integrity, Value Chain and Component Integration, and Information Security. [PDF p. 86]
- Primary AICM domains: MDS Model Development Security and DSP Data Security and Privacy Lifecycle Management. [PDF pp. 95–96]

#### LLM06:2026 Unbounded Consumption

- Primary CWE mappings: CWE-400 Uncontrolled Resource Consumption and CWE-770 Allocation of Resources Without Limits or Throttling. [PDF p. 81]
- Primary AICM domains: AIS Application & Interface Security and BCR Business Continuity Management and Operational Resilience. [PDF p. 96]

#### LLM07:2026 Misinformation

- Primary NIST AI 600-1 categories: Information Integrity, Confabulation, and Human-AI Configuration. [PDF p. 87]
- Primary AIVSS mapping: AIVSS-3 Agent Cascading Failures. [PDF p. 103]

#### LLM08:2026 Hidden Context Exposure

- Primary CWE mapping: CWE-200 Exposure of Sensitive Information to an Unauthorized Actor. [PDF p. 82]
- NIST AI 600-1 maps Information Security as primary and Intellectual Property as supporting. [PDF p. 87]

#### LLM09:2026 Vector and Embedding Weaknesses

- Primary CWE mappings include CWE-200 Exposure of Sensitive Information to an Unauthorized Actor and CWE-285 Improper Authorization. [PDF p. 82]
- Primary AICM domains: IAM Identity & Access Management, DSP Data Security and Privacy Lifecycle Management, and LOG Logging and Monitoring. [PDF p. 98]

#### LLM10:2026 Improper Output Handling

- Primary ATT&CK tactic: TA0002 Execution. [PDF p. 77]
- Primary CWE mappings: CWE-1426 Improper Validation of Generative AI Output, CWE-116 Improper Encoding or Escaping of Output, and CWE-79 Cross-site Scripting (XSS). [PDF p. 83]

### Framework Sources and Versions

The report pins these sources for the crosswalk. [PDF p. 105]

| Framework | Version used |
| --- | --- |
| [OWASP Top 10 for Agentic Applications (ASI)](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/) | 2026, announced 2025-12-09 |
| [OWASP GenAI Data Security (DSGAI)](https://genai.owasp.org/resource/owasp-genai-data-security-risks-mitigations-2026/) | v1.0, 2026-03-17 |
| [MITRE ATLAS](https://github.com/mitre-atlas/atlas-data/blob/main/dist/v6/ATLAS-2026.06.yaml) | content v2026.06, format version 6.0.0 |
| [MITRE ATT&CK](https://attack.mitre.org/versions/v19/tactics/enterprise/) | Enterprise tactics v19.1 |
| [MITRE CWE](https://cwe.mitre.org/) | 4.20 |
| [NIST AI 600-1, Generative AI Profile](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf) | v1.0, July 2024 |
| [NIST AI RMF, AI 100-1](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/) | v1.0, 2023 |
| [CSA AI Controls Matrix (AICM)](https://cloudsecurityalliance.org/artifacts/ai-controls-matrix-v1-1) | v1.1, 2026-06-22 |
| [OWASP AI Vulnerability Scoring System (AIVSS)](https://aivss.owasp.org/assets/publications/AIVSS%20Scoring%20System%20For%20OWASP%20Agentic%20AI%20Core%20Security%20Risks%20v0.8.pdf) | v0.8 |

### References

Adapted from the OWASP GenAI Security Project / OWASP Foundation, [OWASP Top 10 for LLM Applications 2026](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/), Appendix A, pp. 58–105. The coverage indicators and selected mappings were transcribed and reformatted. Licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
