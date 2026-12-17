# Evidence-first fine-tuning, domain adaptation, and confidence evaluation

Date: 2026-12-17. Status: agreed experiment direction; planning only. No training,
model download, hardware purchase, dependency installation, or serving change is implemented.

## Goal and scope

Compare retrieval with learned OWASP knowledge, starting by teaching evidence-based
answering. Preserve that model, then continue training a copy on domain knowledge.
Measure correctness, evidence support, abstention, confidence calibration, and cost
before training, during both stages, and after deployment export.

Use the original pinned OWASP text, not its embedding vectors. Do not retrain the
embedding model or reindex Qdrant for these generator experiments. JSON compliance
is a supporting engineering metric; factual reliability is the primary objective.

## Model lineage and order

Run two independent tracks from the same exact instruction-model revision:

```text
Base B -- BF16/FP16 LoRA --> evidence checkpoint E-L
                              |-- preserve E-L
                              `-- copy adapter; domain SFT --> ED-L

Base B -- 4-bit QLoRA -----> evidence checkpoint E-Q
                              |-- preserve E-Q
                              `-- copy adapter; domain SFT --> ED-Q
```

LoRA and QLoRA are alternative training configurations, not consecutive stages.
The model branch is an immutable artifact lineage, not necessarily a Git branch.
Continue training a copy of the selected evidence adapter with fresh stage-two
optimizer/scheduler state; retain its base revision and quantization configuration.
Do not accidentally create an unrelated fresh adapter in stage two. Record adapter
hashes, parent checkpoint, dataset hash, and trainable parameter counts. Initially
avoid stacked adapters and merge/requantization between stages.

Evidence-only describes the training objective, not guaranteed absence of acquired
domain knowledge: stage-one OWASP examples can also teach facts. Stage-two effects
measure additional domain training after evidence tuning, not pure knowledge
injection into an untouched base model.

Finish the evidence-stage evaluation before domain training. Initially use the same
recipe for both tracks, with rank, target modules, examples, sequence length,
effective batch size, seed and token budget matched where possible. Record any
hardware-driven differences. Compare both native configurations and, where feasible,
a common evaluation precision so quantization is not mistaken for training quality.

## Tools and architecture

- PyTorch and Transformers: model/tokenizer, training computation, evaluation logits.
- PEFT: LoRA adapters and resumable adapter loading.
- TRL SFTTrainer and Datasets: supervised training and explicit dataset formats.
- bitsandbytes: NVIDIA QLoRA with NF4, double quantization, BF16 computation when
  supported; prepare the model for k-bit training before attaching adapters.
- uv: a separate locked training environment or optional dependency group, added
  only when implementation starts. Keep GPU packages out of the default API runtime.
- Existing evaluation code: source validation, expected facts, retrieval snapshots,
  answer review; extend it minimally for confidence and checkpoint reports.
- Versioned JSON manifests, JSONL results and plots: sufficient for the first pilot.
  A hosted experiment tracker is optional, not required.
- Existing AnswerGenerator boundary: serving integration after evaluation. Keep
  training offline and confidence diagnostics outside the production answer schema.

On Apple Silicon, MLX-LM is an alternative backend, but its quantized training is
not automatically identical to the bitsandbytes NF4 recipe. Decide the backend
before claiming a controlled LoRA/QLoRA comparison. Ollama remains an inference
option, not the training engine; use a scoring backend with logits for diagnostics.

## Stage 0 — freeze decisions, sources, and baselines

- Confirm training GPU/VRAM or Mac chip/unified memory, deployment hardware, target
  languages, compute budget, and acceptable latency. These decisions remain open.
- First model candidate: Qwen3-4B-Instruct-2507; benchmark against current Qwen2.5 3B
  and optionally Phi-4-mini-instruct. Choose one checkpoint for the controlled study
  using development results and hardware fit. Pin tokenizer/template and licenses.
- Archive original source hashes, attribution, corpus version, generation prompt,
  software versions, retrieval settings and exact context snapshots.
- Evaluate base model with and without RAG. Freeze retrieval configuration throughout
  generator comparisons; no simultaneous reranker or chunking experiment.
- Resolve evidence-validation issues before datasets become evaluation gates.
  On 2026-12-17, existing held-out draft fails source resolution at h09; combined
  questions include that draft. Passing schema checks alone does not finalize labels.
- Existing questions are evaluation material, never training targets. The combined
  questions-all.json file must not erase the original development/held-out boundary.
  Review prior exposure and semantic overlap before calling any existing batch unseen.

Acceptance: exact model/backend decision, reproducible baseline, validated reviewed
labels, and split manifest. No training until these prerequisites are satisfied.

## Data preparation and leakage controls

Split by source fact/section groups before generating questions or paraphrases.
Assign related questions and all context perturbations of a question to one split.
Keep separate training, checkpoint-validation, calibration/threshold-selection, and
final test data. Freeze the final test before training and inspect it only after
recipes and thresholds are selected. Check source-span and semantic overlap.

Maintain two evaluation strata:

1. Unseen questions about facts exposed during training: measures transfer beyond
   memorizing question wording.
2. Questions about source sections excluded from both training stages: measures
   use of unseen evidence. RAG may retrieve these sections at inference; explicitly
   disclose its additional information access. No-retrieval models cannot be
   expected to acquire excluded facts from this experiment.

Public OWASP facts may already exist in pretraining. Baseline comparisons cannot
prove a fact was newly learned; avoid contamination-free knowledge claims.

Each example records source hashes and spans, fact-group/split IDs, question,
context when applicable, target answer, expected facts, answerability and context
sufficiency labels, generator/reviewer identities and review status. Preserve source
attribution and CC BY-SA dataset obligations; review redistribution terms for
artifacts separately rather than assume a model license follows from data licensing.

Start with a few hundred reviewed stage-one examples if source diversity supports
it. Size is a pilot target, not a quality guarantee. Keep a balanced diagnostic set
and report results at a representative answerability mix as well. Synthetic targets
require source review; separate automated review from human adjudication.

## Stage 1 — evidence-based answering

Training input: production system rules + question + labeled reference passages.
Target: existing GeneratedAnswer JSON with answer and insufficient_evidence fields.
Train correct facts, citation support, abstention, and resistance to instructions
embedded in references. Do not add a confidence field to production JSON.

Cover sufficient evidence, partial evidence missing a required fact, irrelevant but
plausible distractors, multi-source synthesis, conflicting evidence requiring a
qualified answer or abstention, false premises, and injection attempts. Define
expected behavior for each case rather than label every conflict an automatic refusal.
Vary passage order and citation labels; never encourage invented sources.

Use assistant/completion-only loss with verified template masks. Inspect tokenized
examples and truncation before training. Sequence length must include prompt,
evidence and answer; use the generation tokenizer, not the embedding tokenizer.

Pilot starting hypotheses: rank 16, alpha 32, dropout 0.05, all-linear targets,
learning rate around 1e-4, effective batch size around 16 and up to 1–3 epochs.
Adjust only on validation evidence. Use gradient accumulation/checkpointing as
needed; log token counts, trainable parameters, peak memory and wall time.

Evaluate before training, at predefined intermediate steps (initially quarter-epoch
intervals), and after each epoch. Use a short smoke run first. Choose the checkpoint
on validation supported-answer performance with abstention and failure safeguards,
not minimum training loss. Preserve E-L and E-Q immutably.

Acceptance: repeatable runs, checkpoint-level diagnostic curves and supported-answer
comparison with base + RAG, including regressions and null results. Improvement is
not assumed or required to declare an experiment completed.

## Stage 2 — additional domain knowledge from the evidence checkpoint

Copy E-L into ED-L and E-Q into ED-Q. Use source-reviewed question-to-answer SFT
without retrieved context, covering definitions, distinctions, mitigations and
scenarios. This is the initial meaning of domain tuning; raw-text continued
pretraining is a separate future experiment, not silently mixed into this stage.

Use the same JSON envelope if needed for comparable parsing, but no invented [S1]
citations without supplied sources. No-context prompts explicitly permit answers
from learned domain knowledge. Evidence-only instructions cannot reasonably require
a no-context model to both answer and use supplied sources.

Include reviewed unsupported/out-of-scope examples teaching refusal; absence of a
fact from training alone does not prove that the base model cannot know it. Do not
train made-up confidence targets such as correct answer = confidence 1.0.

Begin with domain SFT alone to measure its effect. Retest the frozen evidence
validation suite throughout stage two for forgetting, unsupported claims and JSON
regression. If needed, introduce a separately labeled domain + evidence replay
variant selected on validation data. Log replay proportion and extra tokens; do not
silently replace the original experiment. Apply the same checkpoint monitoring and
retention process as stage one.

## Comparison matrix

| ID | Model | Inference context | Purpose |
|---|---|---|---|
| B | Untuned base | None | Existing knowledge baseline |
| B-R | Untuned base | Frozen retrieved context | Existing RAG baseline |
| E-R | Evidence-only E-L / E-Q | Same retrieved context | Stage-one benefit |
| ED | Evidence + domain ED-L / ED-Q | None | Requested knowledge-in-weights comparison |
| ED-R | Evidence + domain ED-L / ED-Q | Same retrieved context | Domain-stage effect at fixed retrieval |

Primary practical comparison: E-R versus ED. This deliberately changes training
and information access, so it compares systems, not a causal isolation of LoRA or
retrieval. E-R versus ED-R isolates the added domain stage under fixed context;
ED versus ED-R measures retrieval value for the same trained artifact. Evaluate
LoRA and QLoRA separately. Evidence-only without retrieval is optional and not a
primary success condition because it changes the training input distribution.

Use both frozen production retrieval contexts and controlled evidence conditions
(sufficient, partial, irrelevant, conflicting). Hold decoding and output budgets
fixed; use mode-specific evidence policies. Report literal citation support only
when source passages were supplied. Score learned-domain answers against gold
sources offline even though those sources were absent from the model input.

## Confidence and abstention throughout training

Confidence means a score predicting answer correctness or evidence support, not a
measurement of internal belief. Increased confidence alone is not progress.

Initial measurement protocol, separate from the production answer contract:

1. Generate the answer with the fixed evaluation prompt and retain abstention,
   errors, context and checkpoint identity.
2. In a separate fixed diagnostic prompt, ask the same model for a 0–1 estimate
   that its candidate answer is correct. For RAG also request a separate estimate
   that every material claim is supported by supplied evidence. No gold answer
   or judge result is visible to this probe. Record missing/invalid scores.
3. Score candidates with source-based correctness/support rubrics independently
   of confidence. Hide checkpoint identity and confidence from reviewers where
   feasible. Human-review a sample and disputed cases; label automated judgments.
4. Optionally add normalized answer-token log probabilities as an auxiliary score
   where available. Sequence likelihood is not the probability of factual
   correctness. Treat self-reports and log probabilities as competing estimators.

For answers actually attempted, report reliability diagrams, Brier score against
binary correctness (mean squared probability error), and ECE with frozen binning
and counts. Report the support score separately against support judgments. Never
score the confidence of an abstention sentence as confidence in a substantive answer.
If all-question confidence is desired, use a separately labeled forced-candidate
probe on all questions; those forced answers are diagnostic, not system outputs.

Track at base, every selected checkpoint-validation interval, the selected E
checkpoint, and domain-stage checkpoints. Use the same frozen diagnostic cases so
changes are paired. Repeatedly inspected cases are development data. Keep final
confidence calibration/threshold fitting on the designated calibration set after
checkpoint selection, and evaluate final test only afterward. Report raw and
calibrated scores separately; do not fit calibration on test results.

Report abstention under two distinct definitions:

- Evidence modes: required facts are unsupported by the supplied context.
- Learned-knowledge mode: answers are judged against the allowed domain scope and
  verified facts. Measure error avoidance, but do not claim access to whether the
  model internally knows an answer or equate unseen training facts with unknowability.

Metrics with explicit denominators:

- Correct abstention / cases labeled should abstain.
- Unnecessary abstention / cases labeled should answer.
- Unsupported substantive answers / insufficient-context cases, for evidence modes.
- Correct substantive answers / all requests, with failures counted as unsuccessful.
- Coverage = substantive answers / all requests; answer accuracy among substantive
  answers; report parsing/dependency failures separately, never as abstentions.
- Risk–coverage curves: error rate among answers retained above confidence thresholds
  versus retained fraction, with coverage referenced to all requests. Report native
  abstention separately; if forced-candidate curves are used, label that protocol.
- Compare accuracy at matched coverage and coverage at a preregistered acceptable
  error rate; choose operational thresholds on calibration data, never final test.

Publish paired per-case results, counts and uncertainty. Bootstrap by fact/question
group, keeping paraphrases together; do not treat synthetic variants as independent
observations. The current twenty-question batches are pilot evidence, not sufficient
for strong calibration or production reliability claims.

## Delivery phases and completion

The roadmap assigns each objective a named phase. All are currently planned.
Phases 9–14 prepare distinct behaviors and acceptance checks for a combined SFT
objective, not separate sequential fine-tunes. Confidence is measured before and
throughout training, then calibrated on separate data; this plan does not yet train
an explicit confidence head or add confidence targets to SFT.

### Phase 8 — Model, data splits, and baseline

Select hardware, one instruction-model revision and the training backend. Resolve draft evidence errors, freeze source/fact-group splits and retrieval snapshots, and evaluate the base model with and without RAG.

Completion: Pinned run manifest, reviewed train/validation/calibration/test boundaries, and baseline answer/error/cost measurements.

### Phase 9 — Evidence sufficiency checking

Prepare and review examples distinguishing sufficient, partial, irrelevant and conflicting evidence. Check whether every required fact can be supported. Define qualified-answer versus refusal behavior for conflicts. This is a training objective and diagnostic set; it does not require adding a separate classifier to production.

Completion: Frozen evidence-sufficiency labels and diagnostic cases, including false-positive sufficiency and missed sufficient evidence.

### Phase 10 — Grounded response correctness and completeness

Prepare ideal responses that answer the actual question, cover required facts, preserve security distinctions, and avoid unsupported additions. Include multi-passage synthesis. Define a review rubric for correctness, completeness and relevance.

Completion: Reviewed positive targets and per-answer fact-coverage rubric; verbosity alone earns no credit.

### Phase 11 — Citation accuracy and claim support

Align substantive claims to supplied source labels. Vary passage order and labels. Test both valid label/provenance and whether the cited text actually supports the claim; these are different checks.

Completion: Citation-label validity, supported-claim rate and citation coverage can be scored independently. No citations are invented for no-context domain answers.

### Phase 12 — Abstention and answerability

Add unsupported, partially answerable, out-of-scope and false-premise examples alongside answerable ones. Define evidence-policy abstention separately from learned-knowledge error avoidance. Preserve valid answers rather than rewarding blanket refusal.

Completion: Correct/unnecessary abstention, unsupported answer rates, coverage and answer accuracy have frozen definitions and denominators; failures never count as refusals.

### Phase 13 — Distractors, conflicts, and instruction robustness

Add controlled irrelevant passages, reordered evidence, contradictory passages and prompt-injection attempts inside references. Teach the model to treat references as data and follow the system evidence policy. Keep related perturbations in one data split.

Completion: Reviewed stress-test targets and per-condition correctness/support/abstention results; this is a bounded diagnostic suite, not a security guarantee.

### Phase 14 — Response contract and training-data readiness

Serialize the preceding objectives into the existing answer/insufficient_evidence JSON contract. Validate schema, chat templates, assistant-only loss masks, source attribution and token budgets. Do not silently truncate required evidence or target answers.

Completion: A reviewed combined SFT dataset and tokenized smoke batch with correct masks, sufficient sequence budgets and no split leakage.

### Phase 15 — Confidence measurement and calibration baseline

Implement the separate fixed confidence probe and source-based scoring protocol described in the experiment plan. Establish raw confidence, correctness/support judgments, Brier score, reliability diagrams and risk–coverage measurements before training. Reserve calibration data for later fitting.

Completion: Repeatable baseline diagnostics and checkpoint-evaluation schedule. No arbitrary confidence targets, production confidence field or assumption that higher confidence is better.

### Phase 16 — Evidence-based LoRA and QLoRA training

Run a smoke test, then matched independent LoRA and QLoRA tracks using the combined evidence dataset. Evaluate all preceding behaviors and confidence at scheduled checkpoints. Select on validation results and preserve E-L/E-Q immutably.

Completion: Restorable evidence-only adapters, lineage/config/data hashes, checkpoint curves, resource costs and comparison with base + RAG, including regressions.

### Phase 17 — Branch checkpoints and train domain knowledge

Copy each selected evidence adapter and continue domain question–answer SFT without retrieved context, preserving originals. Reset stage-two optimizer/scheduler state. Monitor retained evidence skills, abstention and confidence throughout. Evidence replay is a separately labeled remedy if validation shows forgetting.

Completion: ED-L/ED-Q artifacts with parent lineage and evidence-versus-domain checkpoint comparisons. Raw-text continued pretraining remains outside this initial recipe.

### Phase 18 — Final system comparison and calibrated abstention

Compare base, base + RAG, evidence-only tuned + RAG, evidence-and-domain tuned without retrieval, and the same domain model + RAG. Fit any confidence calibration and thresholds on calibration data after checkpoint selection; freeze decisions before final testing.

Completion: Held-out results for correctness, support, response validity, abstention, raw/calibrated confidence, matched-coverage accuracy, latency and memory, with counts and grouped uncertainty.

### Phase 19 — Export, deployment verification, and recommendation

Export selected artifacts and verify tokenizer/template/adapter compatibility at deployed precision. Repeat acceptance diagnostics after conversion. Publish the evidence, costs, limitations and recommended configuration; do not change production defaults solely on confidence or JSON improvements.

Completion: Reproducible artifact references and final report. Model weights stay outside Git; training completion is distinct from deployment and verified production behavior.

Required outputs: split/data manifests, training configs and lineage, immutable
checkpoint references, reviewed answer results, calibration/reliability and
risk–coverage plots, resource measurements, limitations, and a recommendation.
Do not promote a serving default based on JSON accuracy or confidence increases alone.
If compute permits, repeat selected recipes with multiple seeds; otherwise disclose
single-seed variability. Match training data/token budgets and report both training
cost and inference latency/memory. Broad searches are outside this first pilot.

Training scripts belong in an offline training area; reusable inference adapters
remain in infrastructure. Add only necessary tests for split leakage, loss masks,
lineage restore, scoring metrics and error/abstention separation when implementing.
No training framework, hosted tracker, agent framework or new database is required
inside the application core.

## References

- [LoRA](https://arxiv.org/abs/2106.09685)
- [QLoRA](https://arxiv.org/abs/2305.14314)
- [PEFT quantization](https://huggingface.co/docs/peft/developer_guides/quantization)
- [TRL SFT and assistant-only loss](https://huggingface.co/docs/trl/sft_trainer)
- [RAFT: evidence-aware domain fine-tuning](https://arxiv.org/abs/2403.10131)
- [Sufficient Context: RAG and guided abstention](https://arxiv.org/abs/2411.06037)
- [Eliciting calibrated confidence](https://arxiv.org/abs/2305.14975)
- [MLX-LM](https://github.com/ml-explore/mlx-lm)
