# Proposal

Current execution status: the explicitly approved utility-selected Qwen3 policy
completed 18,099 captions on 27 December 2026. Independent corpus/raw/release/split
validation passed. See `docs/caption-corpus.md` for measured costs and limitations.
Earlier planning and failed gates below are historical evidence, not overwritten
outcomes. The change remains unarchived; no CNN/RNN/fusion implementation is authorized.

## Why

GridVision needs reproducible English descriptions of its curated car images before the approved GloVe/RNN and concatenation-fusion experiments can begin. Roadmap step 3 must measure caption quality, identifier leakage and local GPU cost before choosing a generator or committing to a full corpus.

## Current milestone and revised scope (12 December 2026)

The original BLIP/Florence benchmark and full 100-image richer-caption review are completed evidence, not discarded work. The user approved stopping full generation after the final quality assessment: major subject/geometry errors, empty cleaned text and lost visual detail prevent production acceptance. Preserve both results trees, raw outputs, all reviews, v5/v6 policies and the failed deletion draft. Do not increase Florence-cleaning complexity further.

This revision plans a bounded instruction-following follow-up: Qwen3-VL-4B-Instruct-GGUF Q4_K_M and Qwen2.5-VL-3B-Instruct-GGUF Q4_K_M, with SmolVLM2-2.2B-Instruct as an alternative. Prefer a separate pinned CUDA llama.cpp process with matched vision assets, leaving the locked PyTorch environment unchanged. The earlier unquantized Qwen preflight is historical evidence and does not exclude GGUF configurations.

Use the exact new class-independent prompt, a failure-focused 20-image development screen, a gated extension to the existing 100-image pilot and a separately reserved, group-disjoint fresh development confirmation set. Stop after the bounded comparison/confirmation report for review. No installation, binary/model download, inference, held-out image access, full corpus, classifier training or archive is authorized by this exploration/planning revision. Future execution requires a separate explicit apply request; earlier conditional Florence full-generation permission is not carried forward.

## What Changes

- Build a reproducible pilot targeting 100 development samples across ten teams, both sources, distinct conservative source groups and varied image conditions. Keep held-out test images and captions outside model, prompt and cleaning-policy selection.
- Preserve the completed BLIP/Florence comparison; add the bounded GGUF instruction-following follow-up and independent development confirmation described in the revised scope. Record unsupported configurations honestly and do not infer a production winner from estimates.
- Introduce a narrow image-pixels/fixed-instructions inference boundary, CUDA batch inference, pinned model/processor revisions, resource measurements, content-keyed caching and interruption recovery.
- Preserve raw caption output and separately produce primary-experiment captions with a consistent, versioned masking policy for team, driver and directly identifying sponsor names, preserving visual descriptions.
- Produce an auditable benchmark report, actual review records, throughput/memory measurements, correlation analysis and full-generation cost estimates. Investigate a representative subset as a documented option without silently changing the dataset or experimental population.
- Freeze the selected model, prompts, generation profile and cleaning policy before any held-out test generation. Implement a separate full-generation stage capable of one caption per retained sample, immutable caption manifests and independent coverage/provenance validation. Initial application prioritizes the pilot and stops for selection review before full generation.

## Capabilities

### New Capabilities

- `caption-model-benchmark`: Development-only pilot selection, comparable quality/resource evaluation, documented selection and representative-subset investigation.
- `local-caption-inference`: Local revision-pinned model execution with metadata-free model inputs, bounded GPU use and recoverable content-keyed inference.
- `caption-corpus-release`: Deterministic identifier masking, frozen caption policy, complete aligned caption manifests and independent scientific/integrity reporting.

### Modified Capabilities

None. Extend the foundation configuration/CLI and consume the curation release without changing environment, runtime or dataset contracts. Foundation and curation specifications are now archived/main; curation was separately approved, synchronized and committed as 7ac75f4 before this implementation.

## Impact

Proposed implementation adds small captioning modules, typed YAML settings, CLI stages, offline synthetic tests, model-backed CUDA acceptance checks and workflow documentation. The earlier caption dependency extra is implemented and locked. The follow-up plans a separate portable llama.cpp runtime and explicit model/vision files, without changing `pyproject.toml`, `uv.lock`, PyTorch or Torchvision. Engine binaries and GGUF artifacts need their own version/hash manifest and real CUDA smoke verification after execution approval.

The baseline is validated dataset release `2e499524895fae75035d0722`: 18,099 samples, 4,324 conservative groups, ten teams; 14,479 development and 3,620 test samples. Caption artifacts live outside its frozen directories. Raw datasets, curated crops, provenance and evaluation partitions remain unchanged. Downloads are explicit future preparation actions; inference is local, with no image upload or hosted model service.

The original scope covered inference and caption preparation; the explicitly approved downstream TF-IDF diagnostic below is the sole classifier exception. Captioner fine-tuning, learned embeddings, full neural classifier training/tuning, fusion implementation and final academic deliverables remain later work. Captions are derived representations of images, not additional independent observations, and no fusion advantage is assumed. This planning request performs no implementation, installation, model download or caption generation.

## Approved downstream feasibility diagnostic (13 December 2026)

The user approved the bounded no-winner result and explicitly authorized one new development-only diagnostic, superseding the earlier prohibition on classifier work only for TF-IDF/Logistic Regression. This is a separate methodology branch, not a pass of 6A.4/6A.5 or a relaxation of the failed visual-quality gates. Imperfect captions may still encode useful discriminative attributes. No additional captioning models, downloads or model exploration are permitted.

Select about 1,000 development samples, targeting 100/team, one sample per conservative source group, retaining existing folds and excluding every reserved confirmation group. Freeze selection and fixed experiment settings before inference. Caption this same set with the existing Qwen3 Q4_K_M and Florence Large MORE_DETAILED_CAPTION/160-token profiles, reuse compatible cached raw text, apply minimal global identifier/number deletion for Qwen3 and unchanged v6 cleaning for Florence. Keep raw/cleaned text, all rows, failures and empty captions.

Run three existing development-fold splits with training-only TF-IDF vocabulary/IDF and fixed Logistic Regression. Compare both modalities with majority, class-prior and uniform-random baselines and training-label permutation sanity checks. Report out-of-fold and per-fold metrics, per-class results, confusion matrices, influential features, caption coverage, residual identifiers/shortcuts and actual computation. This diagnostic is not the required GloVe/LSTM/GRU comparison. Preserve prior evidence and stop with a full-generation recommendation for review, without production freeze, full/test/confirmation generation, CNN/RNN training or archive.

## Explicit utility-based selection and conditional production authorization (13 December 2026)

The user approved Qwen3-VL-4B-Instruct Q4_K_M as the full-corpus candidate based on measured downstream development usefulness (macro-F1 0.769 versus Florence v6 0.660), explicitly without claiming the original caption-quality gates passed. Preserve all earlier failed gates, conditional tasks, raw outputs, cleaning experiments and limitations. No new models or classifier training are authorized.

Lock the exact successful feasibility model/projector revisions, portable runtime/binaries, native template, image/prompt/generation parameters and minimal-global-delete-v1 cleaner before a single final evaluation on the previously reserved 20 development images. Do not tune from confirmation. Report genuine visual quality and coverage; reject serious integrity/generation failures or residual identifiers. Original visual-score thresholds remain historical failed criteria, not newly waived passes.

If these operational/identifier safeguards succeed, the user explicitly authorizes production acceptance and actual CUDA captions for all 18,099 samples, development then test, under this identical locked policy. Reuse only exact-content/exact-generation compatible caches, preserve every source group/fold/partition and every raw/clean/failed row, checkpoint safely and independently validate coverage, filtering, checksums and immutable data. Test captions are processed/audited only under frozen rules, never used for selection or optimization. Finish with measured costs, quality/coverage limitations, tests/raw integrity/frozen-release/strict OpenSpec results and academic evidence. Do not train neural classifiers or archive.
