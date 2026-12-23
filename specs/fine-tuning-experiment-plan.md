# Evidence-first fine-tuning, domain adaptation, and confidence evaluation

Updated: 2026-12-23. Status: model selected; dataset preparation and training planned. No training,
model download, hardware purchase, dependency installation, or serving change is implemented.

## Confirmed decisions and next action

- Selected model: `Qwen/Qwen3-4B`, following the user's selection on 2026-12-23.
  This replaces the earlier `Qwen3-4B-Instruct-2507` candidate; do not silently
  substitute that checkpoint, Qwen3.5, or another model. Pin the exact model and
  tokenizer revisions during Phase 8.1. Use non-thinking mode for this initial
  JSON-answer experiment; verify `enable_thinking=False`, template behavior and
  loss masks in the selected backend before training.
- The assistant generates the questions, source-grounded ideal answers, expected
  facts and abstention cases from the pinned local documents. The user does not
  need to write the dataset. Record the actual generator identity and prompts;
  no additional generation service or different model is assumed.
- Separate training from evaluation before generating examples. Validation,
  calibration and final test are distinct, and none enters either training stage.
- Initial scope: OWASP question answering, evidence use and abstention. Training
  broad code-vulnerability detection requires a separate verified code dataset.
- Keep both existing LoRA and QLoRA experiment tracks. Execute them incrementally
  on a compatible backend, not simultaneously as a prerequisite to the first pilot.
  Hardware/backend selection remains open and does not block source preparation.

Next action: Phase 8.1 records the model configuration and available hardware;
Phases 8.2–8.3 inventory sources and freeze their split assignments. Generate the
first small training-only batch after those assignments exist. This update records
the work to do; no Q&A dataset has been generated or validated yet.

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
- Model selected: `Qwen/Qwen3-4B`. Pin its revision, tokenizer, non-thinking chat
  template configuration and license. Evaluate this selected model; further model
  selection is not a prerequisite. Current Qwen2.5 3B results remain historical
  context, not a matched baseline for the new model.
- Archive original source hashes, attribution, corpus version, generation prompt,
  software versions, retrieval settings and exact context snapshots.
- Evaluate base model with and without RAG. Freeze retrieval configuration throughout
  generator comparisons; no simultaneous reranker or chunking experiment.
- Resolve evidence-validation issues before datasets become evaluation gates.
  On 2026-12-17, the held-out draft was recorded as failing source resolution at
  h09; recheck it against current sources. Combined questions include that draft.
  Passing schema checks alone does not finalize labels.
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

The primary final test uses source fact/section groups excluded from both training
stages, including their context passages and QA-generation inputs. RAG may retrieve
these sections at inference; disclose its additional information access. No-retrieval
models cannot be expected to acquire excluded facts from this experiment.

An optional secondary test may measure new questions about trained facts, but only
with genuinely distinct, reserved question/scenario families. Label it explicitly
as seen-fact generalization, report it separately, and never describe it as a
source-disjoint test. Training paraphrases are not held-out questions. This optional
stratum is not required for the initial pilot.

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

## Dataset construction — assistant-owned work in small batches

### A. Inventory, group and split before generation (Phase 8)

1. Inventory the ten local Markdown documents; record canonical source URLs,
   attribution, source versions, SHA-256 hashes, headings and exact source spans.
   Validate local provenance and cited statements before using them as gold facts.
2. Build a fact inventory. Each fact has a stable ID, supporting spans and a topic.
   Group semantically equivalent facts, linked scenarios and overlapping sections
   together, including duplicates across files. The split unit is this group,
   not an individual question or retrieval chunk.
3. Inventory all existing `evaluation/` question batches and their source groups.
   Keep their questions, answers and paraphrases out of training. Previously used
   batches remain development/regression material; an existing held-out draft is
   eligible for final testing only after exposure and source-label review. Reserve
   overlapping fact groups from new training too. The prior h09 issue must be
   rechecked against current sources rather than assumed still present or fixed.
4. Assign the remaining eligible groups using a recorded deterministic seed:

   | Split | Target share of eligible groups | Allowed use |
   |---|---:|---|
   | Train | 70% | Gradient updates in both evidence and domain stages |
   | Validation | 10% | Recipe and checkpoint selection |
   | Calibration | 10% | Confidence fitting and threshold selection after checkpoint selection |
   | Test | 10% | Final comparison after recipes and thresholds are locked |

   These shares are approximate group allocations, not row quotas. Balance topic
   and answerability coverage where feasible. Legacy evaluation reservations are
   reported separately. If grouping/reservations leave too little independent data,
   report the shortfall and reduce the pilot or add verified sources; never relax
   separation merely to fill a quota.
5. Freeze `sources.json` and `splits.json` with hashes, group membership, seed,
   exclusions and split-policy version. A fact group has exactly one primary split.
   Every derived question, answer, paraphrase, evidence perturbation and stage-two
   domain example inherits that split. New related facts join the existing group.

For source-disjoint dataset generation, supporting passages, distractors, conflicts
and generation prompts must use only that split's source groups. Multi-source
examples require all involved groups to belong to the same split; otherwise omit
the combination or revise the group assignment before freezing. Training generation
must not receive test questions, gold answers or reserved source passages as examples.
Production retrieval snapshots may contain mixed-split passages at evaluation time;
keep those separate from the controlled split-owned context set and disclose them.

### B. Generate and review Q&A batches (Phases 9–13)

- The assistant first drafts 20–30 train examples across eligible training topics.
  Each includes a question, exact supporting spans, required facts, ideal JSON
  answer, evidence-sufficiency label and explanation of that label in metadata.
- Use definitions, comparisons, applied scenarios and multi-passage questions.
  Add partial/irrelevant evidence, false premises, bounded instruction-robustness
  cases and qualified answers. Record which cases should answer versus abstain;
  do not infer answerability merely from whether a topic appeared during training.
- Review each target against the pinned source; reject unsupported additions,
  ambiguity, incorrect citations, trivial label clues and near-duplicate questions.
  Validate source spans and schema programmatically. Self-review is recorded as
  assistant review, never independent expert or human adjudication. Mark uncertain
  targets `needs_review` and exclude them; record later human review separately.
- Expand approved training data in batches of roughly 25–50. Aim initially for
  200–500 approved evidence-training examples only if source diversity permits.
  This count is a planning target, not an executed result or statistical guarantee.
- Generate validation, calibration and final-test Q&A from their own reserved groups
  in separate generation inputs. Apply the same predeclared rubric and a comparable
  task mix. Finish and freeze their labels before any adapter training. Do not copy
  or edit training questions into these splits. Generation by the same assistant is
  synthetic evaluation with possible shared biases; report that limitation.
- Prepare no-context domain Q&A from train-owned facts, preserving split ownership
  and provenance. Remove source-label citations from those targets, retain offline
  gold evidence, and explicitly permit learned knowledge in their system prompt.
  Keep the domain and evidence exports separate. Never strip context blindly when
  a question refers to "this passage" or depends on a fabricated/conflicting context.

### C. Master records, exports and checks (Phase 14)

Planned repository layout (not created by this planning update):

| Path | Contents |
|---|---|
| `training/datasets/v1/sources.json` | Source identities, hashes, attribution and spans |
| `training/datasets/v1/facts.jsonl` | Facts, support and linked group IDs |
| `training/datasets/v1/splits.json` | Frozen group ownership, seed and exclusions |
| `training/datasets/v1/master/{split}.jsonl` | Reviewed examples with provenance; one file per split |
| `training/datasets/v1/evidence/{split}.jsonl` | Conversation exports for evidence answering |
| `training/datasets/v1/domain/{split}.jsonl` | Conversation exports for no-context domain QA |
| `training/datasets/v1/review.json` | Label review, duplicate/overlap audit, counts and limitations |
| `training/configs/` | Pinned model, backend, training and evaluation configurations |

Here `{split}` is `train`, `validation`, `calibration` or `test`; it is not a combined
dataset file. Each master row contains `id`, `split`, `task`, `fact_group_ids`,
`question_family_id`, `question`, `contexts` (labels, text and exact source spans),
`target` (`answer`, `insufficient_evidence`), `expected_facts`, `should_abstain`,
`evidence_condition`, `label_reason`, generator identity/prompt version, reviewer
identity, review status and source hashes. Domain rows may have no input contexts
but must preserve their gold support in separate metadata.

Training exports contain `messages` with `system`, `user` and `assistant` turns;
the assistant content is serialized `GeneratedAnswer` JSON. Metadata and gold labels
are not appended to the user prompt. Use the existing production evidence policy
for evidence rows and a distinct learned-knowledge policy for domain rows. Persist
actual token counts with the selected tokenizer in the readiness report.

Required readiness checks:

- No shared primary fact group, question-family ID, row ID or duplicate question
  across train, validation, calibration and test. Check semantic near-duplicates
  and source-span overlap, not just string identity. Audit against legacy evaluation.
- No reserved evaluation source spans inside either training export or its
  generation prompts, including distractors and stage-two targets.
- Every exported row is reviewed, schema-valid and source-supported; abstentions
  have a reviewed reason, and all citation labels resolve to supplied support.
- The training loader allowlists only `evidence/train.jsonl` or `domain/train.jsonl`
  and uses explicit paths, never a directory glob or combined dataset. Validation
  is evaluation-only; calibration and test files stay out of training-job inputs.
- Verify chat templates, assistant/completion-only loss masks, EOS handling and
  complete prompt-plus-answer lengths. No silent evidence/target truncation.
- Hash each split/export, record counts by topic/task/answerability, and freeze
  the version before the smoke run. Changes after test inspection require a new
  experiment version and fresh final-test cases for new generalization claims.

Final-test access policy: dataset construction and source-label review may inspect
the test before freezing. After freezing, do not inspect model test outputs or
scores to tune prompts, recipes, examples, checkpoints or thresholds. Use validation
for iteration. Produce the final paired test report once all decisions are locked;
archive results and distinguish any later exploratory reuse from held-out evidence.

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

Phase numbering remains aligned with the implementation roadmap. Each checkbox is
one small deliverable; all execution tasks below are pending. The model selection
is complete, but revision pinning, dataset generation and training are not.
Phases 9–14 prepare one combined evidence SFT dataset, not six successive fine-tunes.

### Phase 8 — Pin Qwen3-4B and separate source groups

- [ ] **8.1 Model configuration:** record `Qwen/Qwen3-4B`, exact model/tokenizer
  revisions, non-thinking mode, license and available hardware/backend. Source
  preparation may proceed while hardware is unresolved; GPU work waits for it.
- [ ] **8.2 Source inventory:** hash documents, verify provenance, extract supported
  facts and exact spans, group overlapping facts, and audit existing evaluation exposure.
- [ ] **8.3 Split manifest:** reserve legacy evaluation groups; assign eligible
  groups approximately 70/10/10/10 to train/validation/calibration/test and freeze
  assignments before generating Q&A. Publish topic/group counts and shortfalls.
- [ ] **8.4 Baseline specification:** freeze retrieval, prompts, decoding, output
  budgets and scoring rubric. Actual new-model baseline measurements occur in
  Phase 15 after reviewed evaluation datasets exist and before adapter training.

Completion: Selected checkpoint/configuration, source/fact inventory and frozen
split manifest; no question generation before source-group assignment.

### Phase 9 — Generate the first evidence-answering Q&A batch

- [ ] **9.1 Assistant generation:** draft 20–30 train-only Q&A records from assigned
  sources, with spans, expected facts, sufficiency labels and ideal JSON answers.
- [ ] **9.2 Source review:** verify every target claim and label; mark assistant
  review honestly, reject uncertain cases and record the rubric/prompt version.
- [ ] **9.3 Dataset sample check:** inspect task diversity and ambiguity, revise the
  train sample before scaling, and preserve the frozen evaluation boundaries.

Completion: First reviewed training batch and a repeatable generation/review recipe.

### Phase 10 — Expand grounded questions and prepare domain pairs

- [ ] **10.1 Training batches:** generate and review roughly 25–50 examples at a
  time; aim for 200–500 evidence-training rows if source diversity supports them.
- [ ] **10.2 Task coverage:** add definitions, comparisons, applied scenarios and
  multi-passage synthesis; track fact coverage rather than paraphrase counts alone.
- [ ] **10.3 Domain pairs:** prepare source-reviewed no-context Q&A using train
  groups, with a learned-knowledge prompt and offline gold support, without citations
  to absent passages. Audit duplicates and question wording for context dependence.

Completion: Reviewed positive targets for both stages with split ownership intact.

### Phase 11 — Validate citation accuracy and claim support

- [ ] **11.1 Claim alignment:** check each claim against exact cited source spans.
- [ ] **11.2 Label variation:** vary passage order and labels within the row's split;
  verify label validity and semantic support as separate checks.
- [ ] **11.3 Citation audit:** remove invented sources, unsupported additions and
  passage-label citations from no-context targets.

Completion: Citation support/coverage rubric and reviewed source-grounded answers.

### Phase 12 — Add abstention and partial-evidence cases

- [ ] **12.1 Negative cases:** generate missing-fact, irrelevant-evidence,
  out-of-scope and false-premise examples from split-owned sources.
- [ ] **12.2 Behavior labels:** define qualified-answer versus abstention targets;
  pair insufficient-evidence cases with sufficient cases in the same split.
- [ ] **12.3 Balance check:** count should-answer/should-abstain cases and check that
  targets do not reward blanket refusal or reveal labels through wording artifacts.

Completion: Reviewed answerability labels, correct/unnecessary abstention metrics
and explicit separation between insufficient evidence and learned-knowledge errors.

### Phase 13 — Add robustness cases and freeze evaluation Q&A

- [ ] **13.1 Perturbations:** add reordered passages, distractors, conflicts and
  bounded instruction-robustness cases. All variants retain their original split.
- [ ] **13.2 Evaluation generation:** the assistant generates separate validation,
  calibration and test Q&A from their assigned groups, using the fixed rubric and
  separate inputs; no training questions or answers are copied into evaluation.
- [ ] **13.3 Label freeze:** source-review evaluation targets, recheck draft evidence
  issues and semantic overlap, then freeze test labels before training. Report
  same-generator evaluation limitations; later iteration uses validation only.

Completion: Reviewed robustness cases and independently stored frozen evaluation
splits, with all variants and cross-source combinations audited for group ownership.

### Phase 14 — Export datasets and verify training readiness

- [ ] **14.1 Serialization:** write master records and separate evidence/domain
  conversation JSONL exports for each split using the existing response contract.
- [ ] **14.2 Leakage audit:** verify group/family/span separation and exact/semantic
  duplicate checks across splits, both stages and legacy evaluation batches.
- [ ] **14.3 Tokenization:** inspect chat templates, assistant loss masks, EOS and
  full token budgets with Qwen3's pinned tokenizer; reject silent truncation.
- [ ] **14.4 Freeze release:** record dataset hashes, topic/task counts and review
  status. Verify train-only loader paths; exclude calibration/test from job inputs.

Completion: Versioned, reviewed datasets and a correctly masked tokenized smoke
batch; no adapter training until the checks pass.

### Phase 15 — Measure baseline and confidence before training

- [ ] **15.1 Runtime:** create the isolated, locked training environment for the
  selected hardware; pin dependencies and load the chosen model/template.
- [ ] **15.2 Baselines:** evaluate untuned Qwen3-4B with and without frozen RAG on
  validation; record correctness, support, abstention, latency and memory.
- [ ] **15.3 Confidence:** implement the separate diagnostic probe, correctness
  judgments and reliability/risk–coverage reports. Do not fit on calibration yet.
- [ ] **15.4 Monitoring:** fix checkpoint intervals, validation selection criteria
  and error/abstention reporting before starting adapter training.

Completion: Repeatable base-model measurements and checkpoint diagnostics. Final
test remains sealed; no confidence field or invented confidence targets are added.

### Phase 16 — Train evidence adapters incrementally

- [ ] **16.1 Smoke run:** run a short train-only job on a supported adapter recipe;
  verify adapter gradients, finite loss, memory fit and source-grounded outputs.
- [ ] **16.2 First pilot:** train the first compatible track with checkpoint-level
  validation; record exact parameters, tokens, seed, resource costs and failures.
- [ ] **16.3 Matched track:** run the other LoRA/QLoRA configuration when compatible
  hardware is available; preserve the matched recipe and disclose differences.
- [ ] **16.4 Selection:** choose evidence checkpoints on validation supported-answer
  performance and abstention safeguards. Preserve E-L/E-Q and verify adapter restore.

Completion: Restorable evidence adapters, lineage/data/config hashes and validation
curves, including regressions. An unavailable comparison track is marked pending,
not silently removed or reported as completed.

### Phase 17 — Continue domain training on checkpoint copies

- [ ] **17.1 Branch artifacts:** preserve evidence adapters and copy each selected
  adapter with the same base revision; reset stage-two optimizer/scheduler state.
- [ ] **17.2 Domain SFT:** train only on domain/train examples and evaluate domain
  and evidence validation throughout for correctness, abstention and forgetting.
- [ ] **17.3 Retention decision:** if forgetting appears, test an explicitly labeled
  replay variant on validation; record proportions and extra training tokens.

Completion: ED-L/ED-Q artifacts with verified parent lineage and validation results.
Raw-text continued pretraining and explicit confidence training remain separate work.

### Phase 18 — Calibrate, lock decisions and run final tests

- [ ] **18.1 Select:** freeze checkpoints, prompts, decoding and comparison systems
  using validation results. Retain the untuned, RAG and both tuned-stage comparisons.
- [ ] **18.2 Calibrate:** fit confidence calibration and abstention thresholds only
  on calibration data; freeze parameters and the final-test evaluation protocol.
- [ ] **18.3 Final test:** run the locked systems on the frozen test once; publish
  per-case results, counts, grouped uncertainty, accuracy/coverage and costs.

Completion: Held-out system comparison and raw/calibrated reliability results with
synthetic-data, source-access and small-sample limitations explicitly reported.

### Phase 19 — Export and verify deployment behavior

- [ ] **19.1 Export:** save chosen artifacts with tokenizer/template/configuration
  and adapter lineage; keep weights outside Git.
- [ ] **19.2 Verify:** rerun the fixed acceptance diagnostics after conversion at
  deployment precision; report changes without tuning on final-test outcomes.
- [ ] **19.3 Recommend:** publish reproducible artifact references, findings and
  costs; integrate a measured choice through the existing generator boundary.

Completion: Reproducible artifacts and verified deployment behavior. Increased
confidence or valid JSON alone does not justify changing production defaults.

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

- [Selected Qwen3-4B model and chat-template modes](https://huggingface.co/Qwen/Qwen3-4B)

- [LoRA](https://arxiv.org/abs/2106.09685)
- [QLoRA](https://arxiv.org/abs/2305.14314)
- [PEFT quantization](https://huggingface.co/docs/peft/developer_guides/quantization)
- [TRL SFT and assistant-only loss](https://huggingface.co/docs/trl/sft_trainer)
- [RAFT: evidence-aware domain fine-tuning](https://arxiv.org/abs/2403.10131)
- [Sufficient Context: RAG and guided abstention](https://arxiv.org/abs/2411.06037)
- [Eliciting calibrated confidence](https://arxiv.org/abs/2305.14975)
- [MLX-LM](https://github.com/ml-explore/mlx-lm)
