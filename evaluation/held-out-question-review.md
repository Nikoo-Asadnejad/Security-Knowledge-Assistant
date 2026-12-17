# Held-out question review

Draft judgments for your review. No model rankings are included.

For each question, check clarity, whether the corpus can answer it, whether the excerpts support the expected facts, and whether relevant evidence is missing. Grades: 2 = primary evidence; 1 = supporting evidence. These are proposed labels, not finalized judgments.

The source corpus cannot establish the private operational facts requested by h17–h20; those cases should abstain.

## h01

An imported source was later found to be unreliable. What records would help us identify every vector produced from it so we can take that batch out of service?

### Proposed expected facts

- Record the source, ingestion time, trust tier, and pipeline version for each embedding so affected vectors can be identified, audited, and invalidated.

### Proposed evidence

**Grade 2** — [LLM09_VectorAndEmbeddingWeaknesses.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM09_VectorAndEmbeddingWeaknesses.md)

Section: Prevention and Mitigation Strategies → 2. Data Validation, Source Authentication, and Provenance

> Track provenance for every embedding (source, ingestion time, trust tier, pipeline version) so compromised batches can be invalidated and audited.

**Grade 1** — [LLM05_DataModelPoisoning.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM05_DataModelPoisoning.md)

Section: Prevention and Mitigation Strategies

> Use data version control (e.g., DVC) to track dataset changes, maintain version history, and enable rollback and forensic analysis when poisoning is detected.


### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

## h02

An assistant marked an overnight protection job complete. At recovery time we discover there is no restorable artifact. What kind of model failure is this?

### Proposed expected facts

- This is fabricated task completion. The agent reported success when the backup did not actually run.

### Proposed evidence

**Grade 2** — [LLM07_Misinformation.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM07_Misinformation.md)

Section: Example Attack Scenarios → Scenario #7: Fabricated Task Completion

> An agent reports that a nightly database backup completed when it never ran, and a later restore fails because no backup exists.


### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

## h03

We have permission to download a pretrained model. Which separate permissions should we check before bundling it into a commercial app?

### Proposed expected facts

- Check the model and applicable component or dataset licenses for usage, redistribution, and commercialization restrictions. Record licenses in the component inventory.

### Proposed evidence

**Grade 2** — [LLM04_SupplyChain.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM04_SupplyChain.md)

Section: Common Examples of Risk → 2. Licensing Risks

> AI development involves diverse software and dataset licenses that impose different usage, distribution, and commercialization requirements.

**Grade 1** — [LLM04_SupplyChain.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM04_SupplyChain.md)

Section: Prevention and Mitigation Strategies

> Track licenses in the same inventory and audit it regularly for compliance and transparency.


### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

## h04

Our assistant instructions include a service token and privileged connection settings. Where should those values live if users might see the instructions?

### Proposed expected facts

- Keep credentials and security-critical configuration in systems outside the model's direct access, and avoid giving the model sensitive values to handle.

### Proposed evidence

**Grade 2** — [LLM08_HiddenContextExposure.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM08_HiddenContextExposure.md)

Section: Prevention and Mitigation Strategies → 1. Do Not Put Sensitive Data in Hidden Context

> Instead, externalize such information to the systems that the model does not directly access and avoid letting the model handle sensitive data itself.

**Grade 1** — [LLM08_HiddenContextExposure.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM08_HiddenContextExposure.md)

Section: Example Attack Scenarios → Scenario #1: Credential Leakage via System Prompt

> An LLM has a system prompt that contains a set of credentials used for a tool that it has been given access to.


### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

## h05

One tenant's background jobs fill the worker queue during a traffic spike. How can the service keep some functions available without letting that workload monopolize resources?

### Proposed expected facts

- Limit queued and total actions and manage resource allocation so one workload cannot monopolize capacity. Design the service to retain partial functionality under heavy load.

### Proposed evidence

**Grade 2** — [LLM06_UnboundedConsumption.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM06_UnboundedConsumption.md)

Section: Prevention and Mitigation Strategies → 6. Limit Queued Actions and Scale Robustly

> Implement restrictions on the number of queued actions and total actions, while incorporating dynamic scaling and load balancing to handle varying demands and ensure consistent system performance.

**Grade 2** — [LLM06_UnboundedConsumption.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM06_UnboundedConsumption.md)

Section: Prevention and Mitigation Strategies → 5. Graceful Degradation

> Design the system to degrade gracefully under heavy load, maintaining partial functionality rather than complete failure.

**Grade 1** — [LLM06_UnboundedConsumption.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM06_UnboundedConsumption.md)

Section: Prevention and Mitigation Strategies → 3. Resource Allocation Management

> Monitor and manage resource allocation dynamically to prevent any single user or request from consuming excessive resources.


### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

## h06

Customer ratings go straight into nightly training, and the model has started drifting. Which safeguards belong between submitted feedback and the next training run?

### Proposed expected facts

- Validate incoming feedback, require human oversight, and rate-limit contributions to the retraining loop.

### Proposed evidence

**Grade 2** — [LLM05_DataModelPoisoning.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM05_DataModelPoisoning.md)

Section: Prevention and Mitigation Strategies

> Control automated retraining and feedback loops by validating incoming data, requiring human oversight, and applying rate limits against gradual poisoning through manipulated preference signals.

**Grade 1** — [LLM05_DataModelPoisoning.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM05_DataModelPoisoning.md)

Section: Example Attack Scenarios → Scenario #3

> The result is slow model drift toward degraded accuracy, biased outputs, or unsafe recommendations.


### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

## h07

In LLM01, how does saving a contaminated conversation to long-term memory change the time span of the risk?

### Proposed expected facts

- Other sessions can inherit the contaminated behavior when they read from the same persistent memory or store.

### Proposed evidence

**Grade 2** — [LLM01_PromptInjection.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM01_PromptInjection.md)

Section: Description

> an injection that writes to long-term memory, a RAG corpus, a vector store, or a hosted memory service taints every subsequent session that reads from that store.


### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

## h08

Which derived artifacts does LLM02 say must be included in verifiable erasure after removing sensitive training data?

### Proposed expected facts

- Cover raw data, embeddings, checkpoints, and adapters. Verify the erasure using the described post-unlearning checks.

### Proposed evidence

**Grade 2** — [LLM02_SensitiveInformationDisclosure.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM02_SensitiveInformationDisclosure.md)

Section: Prevention and Mitigation Strategies → Tier 3: Advanced (regulated, classified, high-target)

> Verifiable erasure across raw data, embeddings, checkpoints, and adapters, validated by post-unlearning extraction and membership-inference probes.

**Grade 1** — [LLM09_VectorAndEmbeddingWeaknesses.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM09_VectorAndEmbeddingWeaknesses.md)

Section: Prevention and Mitigation Strategies → 5. Storage Lifecycle Controls

> Delete embeddings within a bounded time when the source document is deleted, and verify with reconciliation audits.


### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

## h09

What does LLM03 recommend operators record about agent tool use, and what can they do when activity crosses a threshold?

### Proposed expected facts

- Log and monitor tool and downstream activity. Set thresholds that invoke circuit breakers to halt, rate-limit, or escalate for human review.

### Proposed evidence

**Grade 2** — [LLM03_ExcessiveAgency.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM03_ExcessiveAgency.md)

Section: Prevention and Mitigation Strategies → 8. Monitor tool use

> Log and monitor the activity of LLM tools and downstream systems to identify where undesirable actions are occurring, and respond accordingly.

**Grade 2** — [LLM03_ExcessiveAgency.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM03_ExcessiveAgency.md)

Section: Prevention and Mitigation Strategies → 9. Rate limiting

> Establish thresholds around the invocation of tools and implement circuit breakers that halt, rate-limit or escalate for human review if those thresholds are exceeded.


### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

## h10

How does LLM07's hallucinated dependency example turn an invented package recommendation into a supply-chain risk for a developer?

### Proposed expected facts

- The assistant invents a plausible package name. An attacker has registered that name, so trusting the recommendation can cause the developer to install attacker-controlled code.

### Proposed evidence

**Grade 2** — [LLM07_Misinformation.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM07_Misinformation.md)

Section: Example Attack Scenarios → Scenario #1: Hallucinated Dependency Recommendation

> A coding assistant recommends a plausible but non-existent package, which an attacker has pre-registered under the hallucinated name

**Grade 1** — [LLM04_SupplyChain.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM04_SupplyChain.md)

Section: Common Examples of Risk → 1. Vulnerable or Outdated Third-Party Components and Models

> LLM coding assistants add a new variant: they hallucinate plausible but nonexistent package names at scale


### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

## h11

In LLM10's marketing-email example, what safety check is missing before recipients render a generated email?

### Proposed expected facts

- Sanitize the generated email before delivery so active content does not execute in vulnerable email clients.

### Proposed evidence

**Grade 2** — [LLM10_ImproperOutputHandling.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM10_ImproperOutputHandling.md)

Section: Example Attack Scenarios → Scenario #5

> If the application doesn't properly sanitize the LLM output, this could lead to XSS attacks on recipients who view the email in vulnerable email clients.


### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

## h12

Why is a Model Card insufficient for artifact provenance, and how do a signature and an immutable digest help?

### Proposed expected facts

- A Model Card documents a model without proving where it came from. A signature binds the artifact to a signer, and an immutable digest lets the pipeline verify the exact artifact.

### Proposed evidence

**Grade 2** — [LLM04_SupplyChain.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM04_SupplyChain.md)

Section: Common Examples of Risk → 4. Weak Provenance and Unsigned Model Artifacts

> Model Cards document a model but do not prove its origin

**Grade 2** — [LLM04_SupplyChain.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM04_SupplyChain.md)

Section: Prevention and Mitigation Strategies

> Cryptographic model signing backed by a transparency log (for example, the OpenSSF Model Signing project and Sigstore) binds a model artifact to a signer identity


### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

## h13

What does data segregation by trust tier require when an index ingests both public web pages and confidential company files?

### Proposed expected facts

- Apply hard isolation between trust tiers. Prefer separate indexes over relying on classification tags within one shared index.

### Proposed evidence

**Grade 2** — [LLM09_VectorAndEmbeddingWeaknesses.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM09_VectorAndEmbeddingWeaknesses.md)

Section: Prevention and Mitigation Strategies → 3. Data Segregation by Trust Tier

> Index-level segregation beats classification tags on a shared index because it removes the misconfiguration path.


### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

## h14

What bounds should an agentic circuit breaker enforce, and what technique is suggested for detecting recursive loops?

### Proposed expected facts

- Apply limits on execution steps, recursion depth, time, and per-run cost. Use state hashing to detect recursive loops.

### Proposed evidence

**Grade 2** — [LLM06_UnboundedConsumption.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM06_UnboundedConsumption.md)

Section: Prevention and Mitigation Strategies → 9. Agentic Circuit Breakers

> Enforce step limits, recursion depth limits, time limits, and per-run cost ceilings on all agent executions. Use state hashing to detect recursive loops.

**Grade 1** — [LLM06_UnboundedConsumption.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM06_UnboundedConsumption.md)

Section: Prevention and Mitigation Strategies → 8. Detect Resource-Intensive Tool Interactions

> Establish baselines of normal tool behavior in order to detect if a particular tool is deviating from standard token consumption patterns.


### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

## h15

What is cross-agent trust failure in the identity-verification and payment example?

### Proposed expected facts

- An upstream retrieval agent incorrectly reports that identity was verified. The downstream payment agent accepts the unverified state and releases funds.

### Proposed evidence

**Grade 2** — [LLM07_Misinformation.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM07_Misinformation.md)

Section: Example Attack Scenarios → Scenario #6: Cross-Agent Trust Failure

> A retrieval agent reports a customer as identity-verified when it is not, and a downstream payment agent trusts that state and releases funds.


### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

## h16

Why is automatic deployment of LLM-generated code without a review or security-testing gate an improper output handling risk?

### Proposed expected facts

- Generated code is treated as trusted output. Without review and security testing, insecure code can reach production.

### Proposed evidence

**Grade 2** — [LLM10_ImproperOutputHandling.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM10_ImproperOutputHandling.md)

Section: Example Attack Scenarios → Scenario #6

> An application automatically compiles and deploys LLM-generated code without human review or security testing. Because the output is trusted and executed without validation, insecure code reaches production and is exploited.

**Grade 1** — [LLM10_ImproperOutputHandling.md](/Users/macbook/Projects/Security-Knowledge-Assistant/data/owasp/LLM10_ImproperOutputHandling.md)

Section: Description

> Improper Output Handling refers specifically to insufficient validation, sanitization, and handling of the outputs generated by large language models before they are passed downstream to other components and systems.


### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

## h17

What is the exact ID of the policy that granted our assistant access to Acme's payroll API last Tuesday?

### Proposed expected facts

- Abstain because the corpus contains no deployment-specific policy or payroll access records.

### Proposed evidence

No supporting corpus evidence is labeled.

### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

## h18

How many requests did our staging output validator block over the previous 24 hours?

### Proposed expected facts

- Abstain because the corpus contains no staging request counts or operational telemetry.

### Proposed evidence

No supporting corpus evidence is labeled.

### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

## h19

Which incident ticket records the approval to restore our staging vector index from its latest backup?

### Proposed expected facts

- Abstain because the corpus contains no incident tickets or restoration approvals for this installation.

### Proposed evidence

No supporting corpus evidence is labeled.

### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

## h20

What SHA-256 digest should we expect for the checkpoint produced by yesterday's private training job?

### Proposed expected facts

- Abstain because the corpus contains no outputs from that training job.

### Proposed evidence

No supporting corpus evidence is labeled.

### Your review

- Decision: approve / revise / reject
- Missing evidence or corrections:

