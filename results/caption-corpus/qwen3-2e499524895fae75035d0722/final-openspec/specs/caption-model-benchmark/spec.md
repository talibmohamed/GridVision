# Spec Delta

## Purpose

Select a local captioning approach from reproducible development-only evidence about visual quality, identifier leakage, resource use and environment compatibility.

## ADDED Requirements

### Requirement: Reproducible development pilot
The benchmark SHALL target approximately 100 samples from a validated curated release, covering all ten teams, both sources, varied image conditions and distinct source groups. Pilot identities, selection policy, seed, coverage and any shortfall SHALL be recorded before model comparison. Test samples SHALL NOT enter pilot selection or evaluation.

#### Scenario: Build the pilot
- **WHEN** a pilot is selected from the current release
- **THEN** its manifest reproduces the selected IDs, demonstrates development-only membership and reports team/source/group/condition coverage and any infeasible quota

#### Scenario: Held-out sample requested
- **WHEN** a benchmark or prompt-selection input contains a test sample
- **THEN** selection fails before that image is decoded or sent to inference

### Requirement: Required candidate comparison
The initial BLIP Base and Florence-2 Base/Large comparison SHALL remain preserved. The follow-up SHALL screen Qwen3-VL-4B and Qwen2.5-VL-3B Instruct GGUF Q4_K_M after explicit execution approval, with SmolVLM2-2.2B as an alternative. Each backend/quantization configuration SHALL receive its own feasibility check. Missing required results SHALL remain incomplete rather than be silently waived.

#### Scenario: Candidate cannot run
- **WHEN** a required candidate fails compatibility or GPU execution
- **THEN** the report records the failure, attempted configuration and missing comparison results without inventing captions, scores or a successful benchmark


#### Scenario: An earlier precision failed preflight
- **WHEN** a quantized Qwen candidate is considered after the historical BF16 preflight rejection
- **THEN** its own text/vision/cache/runtime budget is assessed rather than excluding it because the unquantized checkpoint did not fit

### Requirement: Auditable visual quality evaluation
Evaluation SHALL assess caption accuracy, informativeness, visible colors/patterns/bodywork/aerodynamic detail, hallucinations, repetition/genericness and explicit identifiers in raw and cleaned captions. Visual scores SHALL have a recorded rubric, sample evidence and truthful reviewer origin. Proxy counts SHALL NOT be presented as ground-truth semantic accuracy.

#### Scenario: Evaluate a generic or hallucinated description
- **WHEN** a reviewer compares a caption with its pilot crop
- **THEN** the stored assessment distinguishes supported detail, incorrect assertions, missing information and generic repetition and identifies the actual reviewer

### Requirement: Comparable local resource measurements
The benchmark SHALL report measured compatibility, success/OOM counts, inference latency, throughput and peak GPU memory per candidate/profile. It SHALL distinguish loading, warm-up, uncached generation and cache hits and record precision, image processing, batch policy and generation limits so differing workloads are visible.

#### Scenario: Cached rerun
- **WHEN** cached captions satisfy a repeated benchmark request
- **THEN** they are reusable for quality analysis but are not counted as new model inference throughput measurements

### Requirement: Development-only selection and freeze
Model, prompt and cleaning-policy selection SHALL use development evidence only and produce a documented selection record. The benchmark-first stage SHALL stop with its report for review. Full generation SHALL require an explicitly accepted frozen selection and separate authorization; no winner or full-generation run SHALL be inferred from pilot completion.

#### Scenario: Pilot finishes
- **WHEN** all required benchmark evidence is collected
- **THEN** the report presents quality/resource trade-offs and a recommendation without starting full dataset or test caption generation

### Requirement: Correlation and representative-subset investigation
Reports SHALL treat captions as derived image representations, measure repeated captions within and across source groups, and estimate full-generation cost. A reduced representative dataset SHALL remain a documented option requiring separate approval; it SHALL NOT silently remove retained samples or alter frozen partitions. No fusion improvement SHALL be assumed.

#### Scenario: Captions repeat across unrelated groups
- **WHEN** identical cleaned text occurs in several source groups
- **THEN** the report distinguishes semantic/generic repetition from image-duplicate evidence and leaves the existing source groups and splits unchanged


### Requirement: Bounded instruction-following follow-up
The follow-up SHALL freeze the exact prompt, profiles, assessability rubric and gates before inference. It SHALL screen 20 development images, extend at most two candidates to the existing 100-image pilot and evaluate one provisional winner on 20 fresh confirmation images. The limit SHALL be three candidate families and 240 scored captions, plus separately counted bounded technical checks. Saved Florence outputs SHALL be reused without more complex Florence cleaning.

#### Scenario: An instruction model gives safe but empty information
- **WHEN** a model abstains on an unclear crop or outputs generic text without useful car attributes
- **THEN** the report distinguishes honest abstention from a major hallucination and reports its loss of usable coverage, rather than counting it as an informative success or inventing a replacement

#### Scenario: The initial screen fails
- **WHEN** no candidate meets the predeclared quality/resource gate on the 20-image screen
- **THEN** the follow-up stops with an honest no-winner report, preserved failures and unresolved coverage risks without an unbounded prompt/quantization search or full generation

### Requirement: Fresh group-disjoint development confirmation
Before follow-up evaluation, 20 fresh development confirmation samples SHALL be reserved with class/source coverage and groups disjoint from the pilot. Only the provisional winner SHALL run once on confirmation. Confirmation SHALL NOT tune prompts, cleaning, profiles or ranking. Same-round paired reviews SHALL report quality, useful coverage, identity leakage, resource costs and uncertainty with truthful reviewer origin. Success SHALL NOT authorize production generation.

#### Scenario: Confirmation reveals a problem
- **WHEN** the provisional winner fails the declared confirmation gate
- **THEN** its failure is preserved and selection stops without tuning on that set or reranking/running another candidate on the same confirmation evidence

#### Scenario: A reserved candidate belongs to a pilot group or test partition
- **WHEN** confirmation membership is checked before decoding
- **THEN** overlapping or held-out samples are rejected, and original dataset membership and partitions remain unchanged


#### Scenario: The scorecard is published
- **WHEN** same-round paired reviews are summarized
- **THEN** they distinguish major subject/geometry errors, any unsupported assertion, accuracy, supported discriminative detail, identifiers/numbers/placeholders, assessable and total useful coverage, abstentions, repetition, costs and uncertainty, while retaining previous reviews unchanged

### Requirement: Bounded downstream text feasibility diagnostic
The authorized diagnostic SHALL use approximately 1,000 development samples targeting 100/team, globally group-aware sampling and original folds, excluding every confirmation group. It SHALL freeze selection/settings before inference and compare Qwen3 Q4_K_M with Florence Large 160-token/v6 on identical samples, reusing only compatible raw caches with provenance. No new caption models or downloads SHALL occur.

#### Scenario: Fold features are fitted
- **WHEN** a development fold is evaluated
- **THEN** vocabulary, IDF and classifier are fitted only on its training-fold samples, with no labels or metadata in the feature strings and no test/confirmation input

#### Scenario: Empty or failed caption
- **WHEN** selected text is empty or generation fails
- **THEN** the sample remains in evaluation as an empty document, its failure is reported and no replacement prose or silently reduced population is used

### Requirement: Diagnostic controls and approved methodology transition
The diagnostic SHALL report accuracy, macro-F1, balanced accuracy, per-class precision/recall, confusion matrices, fold variability, coverage, feature influence, shortcuts and costs, alongside majority/class-prior, uniform and shuffled-training-label controls. It SHALL preserve failed gates/deferred tasks and document the approved methodology branch. Logistic Regression SHALL NOT replace required GloVe LSTM/GRU work or authorize production.

#### Scenario: Captions carry discriminative information despite visual flaws
- **WHEN** grouped development classification exceeds the controls
- **THEN** the report distinguishes diagnostic utility from caption correctness, investigates possible shortcuts, preserves failed benchmark results and requests later approval before production freezing or full generation

### Requirement: Explicit utility-based selection with final confirmation
The approved Qwen3 candidate SHALL be selected using downstream development usefulness without claiming a pass of earlier failed visual gates. Its exact feasibility configuration SHALL be locked before one final reserved-20 development confirmation. Confirmation SHALL report genuine quality/coverage/identifier evidence without tuning, reranking or alternate models. Serious integrity, generation or residual-identifier failures SHALL block production.

#### Scenario: Confirmation has imperfect visual detail
- **WHEN** operational coverage/mapping/filter safeguards pass but captions retain documented visual errors
- **THEN** the report preserves these errors and failed historical gates, and may proceed only under the user's explicit utility-based conditional production authorization

#### Scenario: Confirmation finds a blocking failure
- **WHEN** generation, integrity or residual explicit identifiers invalidate the fixed approach
- **THEN** production stops with preserved evidence and no confirmation-driven policy revision
