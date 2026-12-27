# Tasks

This is a plan, not execution authorization. As of the 12 December review, Florence full generation is stopped on quality grounds and its earlier conditional execution permission is not active. The new group 6A is planning-only until a separate apply request; it must finish before production selection is reconsidered. No code, environment, model or caption changes occur during proposal creation. A later apply request authorizes only its stated scope. Prioritize the development pilot; stop after group 6 for selection review. Groups 7-8 real-corpus acceptance remain pending until an actual selection is accepted and full generation is explicitly authorized. Synthetic implementation/checks for full-generation capabilities can land earlier without running them on real full/test data. Never invent approvals or mark deferred execution complete.

## 1. Configuration, dependencies and asset preparation

- [x] 1.1 Add the optional typed captioning YAML section, dedicated config, small caption package and CLI stage skeletons reusing foundation logging/seeds; verify old configs/commands still work, invalid settings/protected raw and curated output destinations fail, and imports cause no IO/download. Document stages and their authorization boundaries.
- [x] 1.2 Resolve and lock a caption dependency extra compatible with Python 3.12 and the existing CUDA PyTorch/Torchvision pair; verify frozen installation, imports and dependency-source records without silently changing that pair. Document exact selected versions, any custom Florence code requirements and unsupported combinations.
- [x] 1.3 Implement explicit revision-pinned model/processor preparation and offline loading with asset/license/custom-code metadata; verify fake/local fixtures reject missing revisions without network fallback and default tests/imports cannot trigger downloads. Document cache location and the explicit preparation command.

## 2. Pilot selection and model-input isolation

- [x] 2.1 Implement the deterministic approximately 100-image development pilot with five-per-team/source quotas, distinct groups, quality-provenance joins, condition/fold coverage and indexed QA sheet; verify replay/order stability, honest infeasibility reporting and rejection of test IDs before decode on synthetic grouped fixtures. Document visual tagging origins and freeze the selected manifest before comparison.
- [x] 2.2 Implement the decoded RGB pixels/fixed-instructions adapter boundary and external metadata joins; verify with recording fake processors/models that labels, filenames, paths, EXIF/text metadata, annotations and partition/group IDs never enter inference context. Document why visible logos in pixels and later identifier masking are separate issues.

## 3. Local execution, resource measurement and recovery

- [x] 3.1 Implement the exact BLIP Base and Florence-2 Base/Large adapters, native processors/task decoding, FP16 inference and resolved generation profiles; verify mock task parsing, English-output status flags and integer token handling without assets, plus separately selectable real CUDA smoke entry points. Add optional Qwen only through the documented feasibility path; document all fixed instructions/tokens.
- [x] 3.2 Implement bounded batch probing/retries, inference/cleaning cache identities and durable completed-batch checkpoints; verify injected OOM/interruption recovery, partial writes, missing/failed retries, changed pixels/prompts/settings/rules, preserved raw-cache reuse after cleaning changes and no duplicate final sample rows. Document actual execution profiles and determinism limits.
- [x] 3.3 Implement isolated candidate runs and synchronized timing/peak GPU allocated/reserved-memory reporting with foundation metadata/TensorBoard; verify mocked timing separates load/warm-up/cache hits from uncached inference and reports failures without invented measurements. Document comparable batch-1 and stable-batch profiles and real GPU measurement commands.

## 4. Cleaning, review and scientific reporting

- [x] 4.1 Add the global versioned team/driver/directly identifying sponsor alias rules and deterministic span masking while preserving raw captions; verify class-independent behavior, longest/whole-name aliases, ambiguous color words, visual vocabulary, stable neutral placeholders, idempotent cleanup and unusable/empty results. Document development-only lexicon provenance and residual leakage risk.
- [x] 4.2 Implement raw/cleaned pilot review records, the visual 0-3 rubric, indexed examples and workload counts; verify truthful reviewer origins, missing versus actual ratings, identifier/over-masking evidence and reconcilable candidate/class/source/group summaries on synthetic captions. Document proxy limitations and a feasible 300-caption review workflow without a judge-model service.

## 5. Frozen policy and corpus capability using synthetic data

- [x] 5.1 Implement the accepted-selection record and freeze validation covering model/processor/code revisions, prompt, effective generation/preprocessing/batch policy, cleaning rules and environment identities; verify recommendation is not approval, real full/test execution is denied without acceptance and explicit execution scope, and mismatched policies fail before test decode. Document policy/version transitions.
- [x] 5.2 Implement separate caption generation/manifests, exactly-one-row alignment, draft/completion state and independent validation; verify synthetic full-corpus coverage, raw/cleaned provenance, deterministic cleaning replay, corrupt/stale crop joins, duplicate/mixed-policy rows, missing/unusable captions and unchanged group/fold/partition references. Verify raw and frozen dataset directories are never modified, including by reused validators; document output schema and recovery.

## 6. Authorized real pilot benchmark and selection report

- [x] 6.1 On explicit apply/pilot authorization, verify source-release integrity, select/freeze the real development pilot, prepare pinned required assets and run actual CUDA smoke plus comparable benchmarks for the three required models; verify measured coverage, revisions, resolved profiles, runtime/memory and failures are saved. Attempt optional Qwen only after its bounded feasibility check and report its status honestly; do not generate test captions.
- [x] 6.2 Report actual review counts/estimated effort, inspect pilot image/raw/cleaned evidence and record genuine reviewer scores/notes; refine the global cleaner using development evidence only and rerun compatible cleaning/quality reports as needed. Verify all reported quality scores have evidence/origin, hallucination and genericness findings remain visible, and raw outputs are unchanged.
- [x] 6.3 Produce the benchmark recommendation with required-candidate completeness, cleaned visual detail, identifier/over-masking risks, repeated-caption/group analysis, full-generation time/memory/storage estimates and a development-only representative-subset comparison. Verify counts reconcile, sample/group summaries are distinguished and no classifier scores or test evidence influence selection. Present results and stop for review; do not mark later real generation complete.

## 6A. Bounded instruction-following follow-up (authorized development execution)

- [x] 6A.1 Add the minimal isolated portable llama.cpp backend and pinned GGUF/vision asset manifest without changing the existing Python lock or framework pair; verify metadata-only preflight, disk/VRAM/headroom gates, exact binary/model/vision hashes and licenses, pixel-only local requests and offline/missing-asset failure on synthetic fixtures. After explicit execution approval only, acquire the documented assets and run actual CUDA smoke with recorded offload/context/image policy; record incompatibility and at most one separate technical fallback rather than building a new toolchain or silently using CPU.
- [x] 6A.2 Deterministically reserve a fresh 20-image development confirmation manifest from globally distinct groups outside the existing pilot, then freeze the proposed failure-focused 20-image screen from that pilot; verify sample/group/partition/source joins and reject overlaps/test IDs before decode. Predeclare image-only assessability, exact supplied prompt, generation/resource profile, quality gates and output/time budget before inference. Document that all samples/abstentions remain in coverage denominators and confirmation is fresh to caption selection rather than guaranteed unseen in earlier curation QA.
- [x] 6A.3 Execute the authorized same-20-image Qwen3/Qwen2.5 screen, admitting SmolVLM2 only as the documented alternative within the three-candidate cap; preserve raw/lightly sanitized outputs, real review notes, paired saved Florence v5/v6 comparisons and actual timing/GPU/host-memory/cost/failure evidence. Verify rubric/assessability denominators, identifiers/numbers/placeholders, major errors, unsupported statements and useful detail reconcile; stop if none passes instead of extending cleaning or prompt search.
- [ ] 6A.4 Extend at most two passing candidates to the existing 100-image pilot by reusing their compatible first-20 outputs; verify no extra inference or Florence rerun is mislabeled as required, save all paired assessments/length/repetition/resource tables and representative visuals, and provisionally rank by correctness plus supported discriminative detail before cost/verbosity. Verify the 240-scored-output cap and that confirmation/test data did not affect ranking; document no winner if the full pilot fails the predeclared gate.
- [ ] 6A.5 Freeze the provisional follow-up candidate/profile for a single confirmation attempt only, run it once on the fresh development 20 and independently check joins, content/profile identities and quality gates; verify no confirmation-driven tuning or reranking. Produce a concise docs milestone report and structured results with methods/mathematics, references, configurations/hashes, all failures, costs, visual examples, uncertainty and unresolved full-population coverage. Stop for review without production acceptance/full generation, and preserve the original benchmark/cleaning evidence unchanged.

## 6B. Approved downstream feasibility diagnostic (13 December 2026)

The user explicitly authorizes this separate diagnostic despite failed visual-quality screening. Earlier 6A gates and unchecked tasks remain unchanged; this is not their execution or pass. No additional caption models/downloads, full/test/confirmation generation or production acceptance.

- [x] 6B.1 Freeze a seed-42 development-only sample/config manifest targeting 100/team and one sample/source-group globally, preserving original folds and excluding all reserved confirmation groups; verify joins, group isolation, counts and unchanged prior evidence before decode. Add focused offline checks for forbidden membership, deterministic sampling and fold-only feature fitting.
- [x] 6B.2 Generate the selected captions with existing pinned Qwen3 Q4_K_M and Florence Large 160-token configurations, reuse compatible raw caches with recorded provenance, apply minimal global Qwen identifiers/numbers deletion and unchanged Florence v6 cleaning, preserve every raw/clean/failed/empty row, resume state and real GPU/time/coverage measurements. Verify no forbidden images or earlier evidence changes.
- [x] 6B.3 Execute fixed TF-IDF/Logistic Regression using original three development folds with train-only vocabulary/IDF/classifier; compare both captioners, majority/class-prior/uniform and shuffled-training-label controls. Preserve out-of-fold predictions, accuracy/macro-F1/balanced accuracy, per-class precision/recall, confusion matrices, fold variability, influential features, a fixed color-only shortcut sensitivity and actual computation.
- [x] 6B.4 Independently validate mappings/coverage/fold isolation and preserved source/evidence identities; run tests/Ruff/strict OpenSpec validation and publish concise docs plus structured configs/results/figures/mathematics/costs/failures/limitations. Recommend whether caption utility justifies requesting full generation; stop without production freeze, archive or CNN/RNN training.

## 6C. Explicit utility-based candidate lock and final reserved confirmation

- [x] 6C.1 Record the explicit utility-based decision and immutable exact feasibility candidate lock (model/projector/runtime/template/prompt/generation/image/cleaner/code/environment), preserving failed gates and old evidence; implement scoped confirmation/corpus/cache/retry/validation paths and focused offline safeguards without downloads or environment changes. Verify strict specifications before real confirmation.
- [x] 6C.2 Run the locked candidate once on the existing reserved 20 development samples, record all actual raw/clean captions, visual assessments, coverage, identifier/integrity checks and hardware costs; perform no tuning. Stop on invalidating failures, otherwise record the user's conditional production acceptance with candidate/confirmation evidence. Do not complete historical 6A.4/6A.5.

## 7. After explicit selection acceptance and full-generation authorization

- [x] 7.1 Only after the failed group-6A outcome and group-6B diagnostic are reviewed, a separately approved methodology/coverage decision is recorded and fresh explicit production approval is received, record the actual accepted candidate, prompt and cleaning policy and freeze their complete identities; verify acceptance provenance, explicit execution scope, source-release compatibility and all required benchmark evidence before permitting a full run. If a required candidate failed, obtain an explicit review decision on that incomplete comparison rather than silently waive it.
- [x] 7.2 Generate development then held-out test captions under the same frozen policy, with bounded local batches and recovery; verify exactly 18,099 successful raw/usable cleaned sample records for the unchanged current release or retain truthful partial status with all failures identified. Report actual resource use and preserve every source group, fold and partition; never tune policy from test results or adopt a reduced dataset implicitly.
- [x] 7.3 Independently validate/reload the completed corpus and test cache/resume plus a bounded uncached same-profile development replay; verify content/provenance/policy identities, actual reproducibility limitations, full coverage, repeated-caption statistics and unchanged raw/release/split hashes. Publish completion only if all gates pass and deliver the caption quality/integrity reports and remaining limitations.

## 8. Integration acceptance

- [x] 8.1 Run the existing plus new offline CPU suite, Ruff, separately selected required-candidate and accepted-backend CUDA acceptance checks and strict OpenSpec validation; verify repository ignore behavior, locked setup instructions, all implemented CLI documentation and immutable source evidence. Report measured results and actual task completion without starting embeddings, classifiers or fusion or archiving either change.

## Workflow follow-up

- Archive disposition (27 December 2026, explicitly approved by the user): tasks
  6A.4 and 6A.5 are **unexecuted historical conditional tasks**. The prerequisite
  visual-quality gate failed, so that extension/confirmation pathway stopped.
  The separately approved downstream-utility methodology (6B/6C and group 7)
  superseded it for production selection; it did not pass or execute these tasks.
  Their original unchecked boxes and failed quality evidence remain unchanged.
  The user approved archiving with this truthful 28/30 historical task count.

- Final corpus outcome: 18,099 successful raw and operationally usable cleaned captions;
  independent coverage/checksum/filtering/raw/frozen/grouped-split checks passed.
  Final CPU suite: 68 passed, six GPU tests deselected; historical required-model
  CUDA checks and actual accepted-backend inference/replay remain evidenced.
  Strict OpenSpec validation: seven passed. See `docs/caption-corpus.md`.
  Historical 6A.4/6A.5 remain unchecked, giving 28/30 completed tasks. They are
  unexecuted conditional experiments, not pending permission to bypass failed gates.
  No archive or neural training.

- Measured follow-up status, 12 December 2026: 6A.1–6A.3 completed. All three 20-image screens failed the frozen quality gate; stop rule applied. 6A.4–6A.5 remain unchecked because neither a passing candidate nor a provisional winner exists. The fresh confirmation pixels remain unopened. Reporting portions are preserved in `docs/caption-gguf-benchmark.md`; reporting does not satisfy the unexecuted extension/confirmation acceptance criteria. No gate was relaxed and no production acceptance exists.

- Review this plan before applying it. Review measured pilot results before selecting/freezing and authorizing full generation.
- Any reduced representative experimental dataset needs its own explicit approved view/manifest; it is not an implicit waiver of full caption coverage.
- Review implementation and corpus results before any requested archive/synchronization. Curation's existing lifecycle remains separate.

- 13 December authorization adds group 6B only. It supersedes earlier prohibitions on classifier work solely for this fixed diagnostic and does not retroactively complete 6A.4/6A.5 or authorize production.

- 13 December execution: 6B.1–6B.4 completed on 1,000 development groups with original folds and confirmation exclusion. Qwen3 macro-F1 0.769 versus Florence v6 0.660; controls near chance. Qwen3 is recommended for later approval, not production-accepted. See `docs/caption-text-feasibility.md` and separate evidence. Tasks 6A.4/6A.5 and groups 7–8 remain unchecked; no full/test/confirmation generation or CNN/RNN work occurred.

- Current explicit authorization: the user selected Qwen3 by approved downstream usefulness and authorized final reserved confirmation followed conditionally by all 18,099 captions. Group 6C records this new pathway; failed historical 6A tasks remain unchecked. Production acceptance requires the locked final confirmation safeguards, not an invented visual-gate pass. No neural classifiers or archive.
