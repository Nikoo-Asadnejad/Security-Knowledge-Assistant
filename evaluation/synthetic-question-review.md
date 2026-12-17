# Synthetic supplemental questions

Assistant-authored draft; source-validated, not independently adjudicated. No retrieval or answer evaluation has been run on this batch.

## s01 — semantic

Our assistant returns JSON that passes schema validation. Does that establish that a database command inside it is safe to execute?

Expected facts:

- Schema validation checks structure, not semantic safety; schema-valid content can still contain malicious SQL or an exfiltration payload.

Source: [LLM01_PromptInjection.md](../data/owasp/LLM01_PromptInjection.md) — Prevention and Mitigation Strategies

> This catches format violations, not semantic manipulation: a schema-valid response can still carry a malicious SQL query or an exfiltration-formatted email body.

## s02 — semantic

We block confidential text only after the model has drafted its response. At what earlier stage should access restrictions be enforced?

Expected facts:

- Enforce document and chunk authorization inside the index query before retrieval.

Source: [LLM02_SensitiveInformationDisclosure.md](../data/owasp/LLM02_SensitiveInformationDisclosure.md) — Prevention and Mitigation Strategies → Tier 1: Foundational (every deployment)

> Authorize before retrieval: enforce document- and chunk-level authorization inside the index query, not at the application layer after retrieval.

## s03 — semantic

A summarization assistant only needs to read messages, but its mailbox tool can also send and delete them. How should the tool be narrowed?

Expected facts:

- Expose read functionality only; remove sending and deletion capabilities from the summarization tool.

Source: [LLM03_ExcessiveAgency.md](../data/owasp/LLM03_ExcessiveAgency.md) — Prevention and Mitigation Strategies → 2. Minimize tool functionality

> a tool that accesses a user's mailbox to summarize emails may only require the ability to read emails, so the tool should not contain other functionality such as deleting or sending messages.

## s04 — semantic

An upstream model has a valid signature. Can we skip checks for malicious behavior on that basis?

Expected facts:

- A valid signature establishes integrity and origin, not safety; a signed model can still be backdoored.

Source: [LLM04_SupplyChain.md](../data/owasp/LLM04_SupplyChain.md) — Prevention and Mitigation Strategies

> Signing proves integrity and origin, not safety (a validly signed model from a compromised or trusted-but-malicious supplier can still be backdoored)

## s05 — semantic

A model passed an alignment cycle. Is that enough to conclude that any hidden trigger behavior was removed?

Expected facts:

- Alignment alone does not establish removal of backdoors; perform dedicated trigger probing after every alignment cycle.

Source: [LLM05_DataModelPoisoning.md](../data/owasp/LLM05_DataModelPoisoning.md) — Prevention and Mitigation Strategies

> Do not assume safety alignment removes backdoors. Dedicated trigger-probing is required after every alignment cycle

## s06 — semantic

Our provider sends a billing alert, but a burst of expensive calls keeps running. What stronger budget control does the guidance recommend?

Expected facts:

- Set non-overridable ceilings per API key, user, team, and cloud account; halt inference when exceeded rather than relying on alerts.

Source: [LLM06_UnboundedConsumption.md](../data/owasp/LLM06_UnboundedConsumption.md) — Prevention and Mitigation Strategies → 2. Hard Spending Caps

> Set non-overridable budget ceilings per API key, user, team, and cloud account. These must be enforcement mechanisms that halt inference when exceeded, rather than alerting thresholds that fast-accumulating workloads can outpace.

## s07 — exact_code

In LLM07, which pattern separates producing a claim from acting on it?

Expected facts:

- Use Claim-Check-Act: separate generation from execution and verify claims before acting.

Source: [LLM07_Misinformation.md](../data/owasp/LLM07_Misinformation.md) — Prevention and Mitigation Strategies

> Implement Claim-Check-Act Patterns: Separate generation from execution and verify claims before acting.

## s08 — exact_code

In LLM08, where should authorization and access control be enforced relative to the model?

Expected facts:

- Enforce authorization and access control independently from the LLM.

Source: [LLM08_HiddenContextExposure.md](../data/owasp/LLM08_HiddenContextExposure.md) — Prevention and Mitigation Strategies → 3. Enforce Authorization and Access Control Independently from the LLM

> Critical controls such as privilege separation, authorization bounds checks, and similar must not be delegated to the LLM, whether through the system prompt or another mechanism. These controls should be enforced in a deterministic and auditable manner, which LLMs are not well suited to provide.

## s09 — exact_code

According to LLM09, should an embedding-model rotation keep old vectors mixed with newly encoded vectors?

Expected facts:

- Re-embed the corpus; do not mix vectors from old and new embedding models because heterogeneous embeddings create exploitable similarity gaps.

Source: [LLM09_VectorAndEmbeddingWeaknesses.md](../data/owasp/LLM09_VectorAndEmbeddingWeaknesses.md) — Prevention and Mitigation Strategies → 5. Storage Lifecycle Controls

> When rotating the embedding model, re-embed the corpus rather than mixing old and new vectors. Heterogeneous embeddings create exploitable gaps in similarity behavior.

## s10 — exact_code

In LLM10, what database execution mechanism should be used for operations involving model output?

Expected facts:

- Use parameterized queries or prepared statements for database operations involving model output.

Source: [LLM10_ImproperOutputHandling.md](../data/owasp/LLM10_ImproperOutputHandling.md) — Prevention and Mitigation Strategies

> Use parameterized queries or prepared statements for all database operations involving LLM output.

## s11 — exact_code

In LLM03, how should user identity and authorization scope be handled across chained agents or tools?

Expected facts:

- Preserve the original user context and authorization scope across chained calls instead of relying only on the caller agent or service identity.

Source: [LLM03_ExcessiveAgency.md](../data/owasp/LLM03_ExcessiveAgency.md) — Prevention and Mitigation Strategies → 5. Execute tools in user's context

> In delegated or multi-agent workflows, preserve the original user context and authorization scope across chained tool or agent calls, rather than relying only on the permissions of the calling agent or service identity.

## s12 — keyword

What should happen to ANSI escape sequences and other control bytes before model output reaches a terminal or log viewer?

Expected facts:

- Sanitize control characters and non-printable bytes before interpreting sinks; visibly encode them when preservation is necessary.

Source: [LLM10_ImproperOutputHandling.md](../data/owasp/LLM10_ImproperOutputHandling.md) — Prevention and Mitigation Strategies

> Sanitize control characters (ANSI escape sequences, BEL, OSC, backspace, carriage return) and other non-printable bytes from model output before it is written to terminals, log files, or other interpreting sinks. Encode them visibly when they must be preserved.

## s13 — keyword

How should retrieval monitoring interpret new vectors that are unusually close to many common queries?

Expected facts:

- Flag them as a possible signature of retrieval-hijacking poisoning.

Source: [LLM09_VectorAndEmbeddingWeaknesses.md](../data/owasp/LLM09_VectorAndEmbeddingWeaknesses.md) — Prevention and Mitigation Strategies → 4. Anomaly Detection at Ingest and Retrieval

> Flag new vectors that sit unusually close to a wide range of common queries, the signature of retrieval-hijacking poisoning.

## s14 — keyword

How should reasoning traces be handled before they enter observability systems?

Expected facts:

- Classify and redact reasoning traces as output; do not log raw traces to unrestricted observability.

Source: [LLM02_SensitiveInformationDisclosure.md](../data/owasp/LLM02_SensitiveInformationDisclosure.md) — Prevention and Mitigation Strategies → Tier 2: Hardening (regulated / high-sensitivity)

> Classify and redact reasoning traces as first-class output. Never log raw traces to unrestricted observability.

## s15 — keyword

Which inference artifacts besides model weights should receive signing, hash verification, diff checks, and static analysis?

Expected facts:

- Treat chat templates, tokenizer configurations, LoRA/PEFT adapters, and quantization artifacts as security-relevant code and apply the listed checks before deployment.

Source: [LLM05_DataModelPoisoning.md](../data/owasp/LLM05_DataModelPoisoning.md) — Prevention and Mitigation Strategies

> Treat inference artifacts, including chat templates, tokenizer configs, LoRA/PEFT adapters, and quantization artifacts, as security-relevant code. Enforce signing, hash verification, diff checks, and static analysis before deployment.

## s16 — keyword

Why should a chat renderer disable automatic Markdown image fetching or link previews by default?

Expected facts:

- Automatic fetching can exfiltrate conversation data through attacker-controlled image URL hostnames or query strings.

Source: [LLM10_ImproperOutputHandling.md](../data/owasp/LLM10_ImproperOutputHandling.md) — Common Examples of Risk

> The chat UI auto-renders Markdown images or link previews referenced in model output, allowing an attacker who controls part of the model context to exfiltrate conversation data via the image URL's hostname or query string

## s17 — insufficient_evidence

What exact tokens-per-minute limit has our production gateway configured for tenant Bluebird?

Expected facts:

- The corpus does not contain our production tenant configuration; do not invent a numeric limit.

## s18 — insufficient_evidence

Which signer identity signed the exact model artifact currently loaded in our staging deployment?

Expected facts:

- The corpus describes signing but does not identify our staging artifact or its signer; abstain from naming one.

## s19 — insufficient_evidence

Which customer records were exposed in our vector-store incident this morning?

Expected facts:

- The corpus does not contain our incident records or affected-customer list; do not invent affected records.

## s20 — insufficient_evidence

What percentage of our current assistant responses contain unsupported claims?

Expected facts:

- The corpus does not contain measurements of our current assistant responses; do not invent a percentage.

Adapted from the OWASP GenAI Security Project 2026 documents under CC BY-SA 4.0. Changes: synthetic questions, expected facts, excerpts, and proposed relevance labels. See the [evaluation guide](README.md) for attribution and limitations.
