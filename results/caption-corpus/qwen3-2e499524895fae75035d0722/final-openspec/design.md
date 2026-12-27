# Design

Current outcome: the section-12 utility-based policy is accepted and all 18,099
captions are independently validated. See `docs/caption-corpus.md`. Earlier execution
updates below preserve their historical scope; they do not negate the later explicit
authorization. Historical 6A.4/6A.5 remain unchecked; no archive or neural training.

Execution update (12 December 2026): the approved portable GGUF follow-up has now
run its three bounded development screens. All failed the predeclared quality
gates, so extension and confirmation were not run. See
`docs/caption-gguf-benchmark.md` and the separate `results/caption-gguf/` evidence.
The prospective analysis below is preserved as the original decision record;
its planning-only resource estimates are superseded by those measured results.
No production candidate is accepted, and the original frozen dataset is unchanged.

## Context

See `proposal.md` for motivation and the three delta specifications for acceptance contracts. The academic PDF was read in full: pages 2-3 require embedding/RNN analysis, concatenation fusion, comparisons and cross-validation; page 3 explicitly permits custom datasets enriched with synthetic captions. This change prepares that derived text modality without implementing the downstream models or claiming an optimal generator in advance.

Historical pre-implementation baseline (retained to explain the completed first stage):

- Main foundation specs: `reproducible-environment`, `experiment-runtime`, `developer-workflow`. Curation was separately approved, synchronized to the main specifications and archived at `openspec/changes/archive/2026-12-05-curate-team-classification-dataset/`; commit 7ac75f4 precedes caption implementation.
- Validated release `2e499524895fae75035d0722`: 18,099 samples, 4,324 conservative source groups, ten teams; development 14,479, test 3,620. Its manifest exposes sample/group IDs, source, team, crop path/checksum and partition/fold. Rich quality flags are in the separate checked target provenance, so sampling must join by target ID rather than assume compact rows contain them.
- Every team/source development stratum has at least 52 samples. This supports a 5-per-stratum target by count, but feasibility of 100 distinct source groups and condition coverage must still be checked during pilot selection.
- Python 3.12.16; pinned CUDA PyTorch 2.14.1+cu126/Torchvision 0.29.1+cu126; uv locking, Pillow, NumPy, YAML, sklearn, TensorBoard and standard logging exist. Transformers and its captioning dependencies are absent from the lock. The RTX 3070 Laptop has approximately 8 GiB VRAM; its current free memory is not assumed.
- The typed config rejects unknown sections, CLI currently has foundation/dataset commands, and output checks protect raw storage but do not protect frozen curated directories. Caption commands need their own simple destination exclusion for those directories. Existing CPU tests use synthetic fixtures; model-backed tests must be separately selected.

## Goals / Non-Goals

**Goals:** A small local file-based workflow that measures the required three models, selects a defensible policy using development evidence, and can later produce and validate aligned captions without mutating image data.

**Non-Goals:** Captioner training, a labeling service, a general model-serving framework, hosted inference, automatic ground-truth caption scoring, exhaustive dataset review, full neural classifier/embedding work (except the explicitly approved section-11 diagnostic), image regrouping or automatic dataset reduction. Full generation is a separate execution phase after pilot review and selection acceptance.

## Decisions

### 1. Reuse the foundation and isolate caption artifacts

Add a small `src/gridvision/captions/` package, provisionally `settings`, `pilot`, `inference`, `cleaning`, `reporting`, `pipeline`; keep the three model adapters together until complexity justifies separate files. Reuse dataset record/hash helpers and run metadata rather than introduce a database, service or plugin framework. Add a validated optional `captioning` section and `configs/captions.yaml`; old configs remain valid and imports stay lazy.

Proposed explicit CLI stages:

```text
gridvision captions pilot       select/check development IDs; no model download
gridvision captions prepare     explicitly acquire pinned model/processor assets
gridvision captions benchmark   run local candidates and produce review evidence
gridvision captions freeze      validate an explicitly accepted selection record
gridvision captions generate    execute an authorized scope under that selection
gridvision captions validate    independently verify a caption corpus
```

Preparation is the only downloading stage. Inference uses `local_files_only`/offline settings after assets exist. Store assets under `.cache/huggingface`, pilot/output/checkpoints under `data/interim/captions/` or `data/processed/captions/<caption-id>/`, and small pilot/policy/review/caption manifests under `data/manifests/captions/` and `data/reviews/captions/`. Protect all raw roots and the source release's manifest/artifact directories against writes. Do not copy/mutate its samples or partitions. Existing ignored parent paths already cover bulk artifacts.

### 2. Freeze a development-only pilot before comparison

Target exactly 100 samples: five per each of 20 team/source strata, ten per team, 50 per source, with one sample per conservative source group globally. Use seed 42, sorted IDs and deterministic tie-breaks. Within those quotas favor coverage of development folds, size/aspect bins, boundary/small-target warnings and visually varied views/conditions. Select using development metadata only; verify partition before image decode. No balancing of the full dataset follows from this balanced pilot.

Generate a pilot contact sheet for limited visual condition tagging (photo/render/game/unknown, viewpoint, blur/rotation/truncation). Do not fabricate these tags from source names. Any adjustment remains development-only, records the selection rationale and is frozen before candidate generation. Report achieved condition/fold coverage and unknowns. If distinct-group/quota constraints fail, report the actual feasible allocation and shortfall for review; do not borrow test images or silently reuse groups. Avoid a combinatorial sampling optimizer for a 100-image academic pilot.

Use the same frozen pilot for all candidate profiles. Ground-truth team/source metadata is available to the sampler and evaluator for strata/reporting only. The adapter signature takes an in-memory RGB image batch plus fixed instruction/profile; its input objects contain no file path, EXIF/text metadata, labels, IDs, annotations or partition. Output joins happen outside the adapter. Test this boundary with a recording fake processor/model and adversarial label-bearing paths/metadata. Visible logos in image pixels remain legitimate visual inputs; their textual identifiers are handled in cleaning.

### 3. Compare supported caption tasks, not assumed instruction following

| Candidate | Exact repository | Initial fixed task | Execution |
|---|---|---|---|
| BLIP Base | `Salesforce/blip-image-captioning-base` | image-only captioning, no text prefix | CUDA FP16, greedy |
| Florence-2 Base | `microsoft/Florence-2-base` | `<DETAILED_CAPTION>` | CUDA FP16, greedy |
| Florence-2 Large | `microsoft/Florence-2-large` | `<DETAILED_CAPTION>` | CUDA FP16, greedy |
| Optional Qwen | `Qwen/Qwen2.5-VL-3B-Instruct` | fixed English visual-description instruction | batch 1, bounded image tokens, only if feasible |

BLIP's documented interface supports image-only captioning; it is not assumed to obey an instruction-tuned conversational prompt. Florence uses supported task tokens and task-specific output parsing. Preserve decoder output and extracted raw caption; cleaning operates on caption text, not on serialized task dictionaries. Qwen's proposed instruction is: "Describe the visible racing car in English, focusing on colors, patterns, bodywork and visible aerodynamic components. Describe only what is visible; omit names, brands and identities." No team names, example class descriptions or row-specific prompt additions.

Initial shared generation limits: `do_sample=false`, `num_beams=1`, `max_new_tokens=96`; record EOS/padding IDs, model defaults and resolved generation configuration rather than rely on mutable defaults. Models retain their revision-pinned native image processing; report input resolutions and token lengths because equal output caps do not imply equal work. A detailed-caption alternative, such as Florence's supported `<MORE_DETAILED_CAPTION>`, requires a separately recorded development profile; no unbounded prompt search is planned. Do not substitute `-ft` repositories, BLIP-2 or quantized third-party checkpoints silently.

### 4. Prove compatibility before benchmarking at scale

Add one optional caption dependency extra and deliberately resolve/commit `uv.lock`, preserving Python and the CUDA framework pair. Select compatible Transformers/Hub/tokenizer/safetensors versions; add `timm`, `einops` or other helpers only when the chosen pinned Florence implementation actually requires them. Use native model support where compatible; if custom repository code is necessary, inspect it and pin its code revision as well as weights/processor. Do not copy model-card commands that unpin the environment or install Git HEAD.

Run the existing GPU diagnostic plus a real single-image synchronized inference smoke for each required candidate. Test model/processor APIs, FP16, task decoding and preprocessing in the actual Windows lock. Default attention is an available standard backend; FlashAttention, bitsandbytes, CPU offloading and quantization are not baseline requirements. A failed required candidate remains a missing comparison with diagnostics; changing the core framework requires a separate reviewed decision rather than a silent downgrade.

Assess Qwen only after the required three. At batch 1, start with a bounded image budget (proposed maximum 256 visual tokens, with exact processor pixel bounds recorded) and 96 output tokens. Parameter count alone does not establish 8 GB feasibility. If it cannot fit or needs incompatible extras, report it skipped/unsupported; do not spend the core benchmark implementing Windows quantization support. No CPU fallback is counted as a GPU benchmark.

### 5. Bound memory and measure actual cost

Load one candidate per fresh process to avoid cross-model allocator contamination. Use `eval()` and inference mode; retain integer token tensors while moving image tensors to the declared precision. Start batch 1; probe 2 then 4 on development images and keep the largest stable declared profile with headroom, stopping after the first failed size. On a runtime OOM, halve the unfinished batch to 1, at most one retry per size; save successes and record terminal failures. No automatic changes to image resolution, precision, prompt or output limits during a frozen run.

Separate download/load time, one unscored warm-up, and uncached timed generation. Synchronize CUDA around timed regions and reset/read peak allocated and reserved GPU memory, recording MiB plus free/total memory; optionally log process/system GPU use as a separately labeled measurement. Include decoding/preprocessing in end-to-end images/second and also report generation-only latency, median/p95 batch latency, tokens and failures. Exclude cache hits from throughput. Compare common batch-1 cost alongside each candidate's stable throughput profile. Repeat an uncached timing pass if needed to quantify variability, without pretending every image latency inside a batch is independent.

### 6. Keep review and cleaning small, explicit and reproducible

Store one row per model/sample with raw caption, cleaned caption, flags and a side-by-side image review index. Three candidates on 100 images produce 300 captions (400 if Qwen is admitted); report actual workload before asking for review. Proposed rubric scores accuracy and useful visible detail separately on 0-3 scales, records supported color/pattern/bodywork/component categories, and flags hallucinated facts, generic/repeated phrasing and raw/cleaned identifiers. Accuracy anchors are 0 unsupported/wrong, 1 substantial errors despite some correct facts, 2 mostly correct with minor errors, 3 fully supported visible assertions. Detail anchors are 0 no useful visual detail, 1 generic car/color description, 2 several specific supported attributes, 3 a distinctive supported combination of livery/bodywork/component detail; invisible components are never required. Review both raw and cleaned versions, use anonymized candidate labels where practical, and present example evidence beside aggregate scores. Record image evidence, notes, reviewer identity and human/agent origin; never invent human judgments. Automated language/length/ngram/identifier checks are proxies, not semantic ground truth. Without reference captions, BLEU/CIDEr is not an accuracy measure for this dataset. Do not add a second judge model as mandatory infrastructure.

Cleaning uses a reviewed global lexicon/pattern file covering all ten historical team names/aliases, relevant driver names and directly identifying sponsors. It is not conditioned on the row's label, source or correctness of a recognized name. Initial rules: Unicode/whitespace normalization, longest whole-name/phrase matching with case/alias handling, the same neutral `[identifier]` replacement for all identifier categories, and stable whitespace/punctuation cleanup. Record matched spans/rule IDs and cleaning version. Preserve colors, livery/pattern words and aerodynamic vocabulary. Ambiguous sponsor words need context-sensitive rules so "orange bodywork" survives while an identifying brand phrase is masked. Do not copy the class into a placeholder or infer a replacement team.

Develop the global lexicon from project/domain knowledge and development captions only, store rationale for additions, and audit raw/cleaned pairs for both missed names and over-masking. The lexicon is passed to the cleaner, never the generator. Name-only, empty, non-English or unusable cleaned results are explicit quality failures; preserve raw text and report them. Raw captions are audit/possible future ablation data, not primary classifier input. Residual branding, car numbers, visual colors, placeholder structure and model-pretraining recognition can remain informative; masking does not create statistical independence or prove leakage elimination.

### 7. Make selection a reviewed artifact, then freeze test processing

The benchmark report includes all candidates, failures, class/source and group-aware summaries, raw/cleaned quality, identifier retention/over-masking, generic-caption rates, GPU cost and representative examples. Use hard feasibility/coverage checks followed by a documented quality/cost trade-off; do not hide subjective preferences in an arbitrary weighted score. Recommend the best justified feasible model/profile, without promising fusion gains. The initially applied phase stops with this report and leaves real full-generation tasks pending.

A small accepted `selection.json` references pilot/review/report digests and freezes repository and processor commit SHAs, asset/code identities, task/prompt, generation defaults, native preprocessing/precision/batch-and-retry policy, seed, lock/code identity and cleaning-rule digest. An actual user acceptance is recorded as such; an agent recommendation is not approval. Full generation additionally needs explicit execution authorization. It is permitted to implement and synthetically test the full-stage capability before that checkpoint, but not execute it on real full/development/test data.

After acceptance, generate development first under the same frozen policy; generate test only with an exact matching selection. Test content/captions never participate in prompting, lexicon building, candidate scoring or subset selection. Post-test diagnostics check the frozen rules and completeness; unexpected test identifiers or anomalies are reported, not used to edit the policy. Any revision is a new caption version with development-only justification and transparent disclosure of prior test exposure, rather than a silent test-driven repair.

### 8. Use JSONL records for caching, resume and independent release checks

Two identities keep expensive generation separate from cleaning: inference identity covers crop SHA-256, immutable model/processor/code revisions, effective prompt/generation/preprocessing/precision/batch policy, seed, implementation and lock; cleaning identity adds raw-text digest and rule/code digest. A changed cleaner can reuse compatible raw text but must recompute cleaned text. Store actual batch size and retry history per row; do not guarantee bitwise equality across batching/backends. Semantic profile changes invalidate the appropriate cache and frozen selection.

Write each completed batch durably to a simple checkpoint file and replace it atomically; ignore a temporary/incomplete batch after interruption. A final sorted manifest has exactly one row per sample ID. Matching pixels can reuse an inference cache result but retain separate sample rows; sharing a source group never justifies copying one car's caption to a different crop. Resume retries missing/failed entries, rejects stale fingerprints, and never creates fallback text. This needs no queue server or elaborate filesystem abstraction.

Caption rows retain sample/target/group IDs, source-release ID, existing partition/fold, crop SHA-256, inference/cleaning identities, raw caption, cleaned caption, raw model-output reference, mask evidence, execution status and quality flags. Dataset labels stay in evaluator metadata, not model input or primary text features. Preserve model/processor licenses and attribution with pinned asset metadata.

Independent validation reloads the source manifest, selection, caption rows and artifacts: exact expected ID coverage; one successful raw and usable cleaned caption per retained sample; crop checksums; policy consistency; matching group/partition/fold; deterministic cleaning replay; no fabricated failures or identifier matches remaining under frozen rules. Hash source release records/splits and run the existing raw/release integrity checks before/after accepted full generation, writing validator outputs into caption directories. Validation must not call a dataset function that writes into the source release. Partial/failed corpora remain drafts and cannot claim 18,099 usable captions. Publishing writes a caption completion marker only after checks pass; prior caption releases remain immutable.

### 9. Investigate representativeness without silently shrinking the task

Report cleaned exact repeats, normalized text hashes and simple token/ngram overlap within versus across groups, by source/class where available. Equal captions across unrelated images indicate genericity, not proof of hidden image duplicates; do not merge image groups or resplit. Report sample-weighted and source-group-weighted summaries so repeated variants do not masquerade as independent evidence.

Estimate full local generation time from measured throughput, startup/IO, retries and 18,099 crops, explicitly labeling estimates. Compare a development-only representative option, such as one deterministic eligible crop per group and class, with full coverage: retained class/source/condition support, expected time savings and lost visual diversity. Multi-class groups are not necessarily one car/photo, so one-per-group is not automatically an adequate dataset. The default complete corpus remains one caption per retained sample. Any reduced experimental view needs a separately approved manifest and compatible modality comparisons under the existing partitions; do not remove samples or create a new test set here.

## Risks / Trade-offs

- [Transformers/custom-code drift] -> Pin compatible tested assets and dependency versions; report unsupported required candidates rather than silently changing the foundation.
- [8 GB VRAM and laptop thermal variability] -> Sequential models, bounded generation/batches, actual CUDA peaks, warm-up separation and measured variability. Qwen remains optional.
- [Generic captions lose team-relevant detail] -> Compare cleaned visual informativeness as well as raw fluency; do not select by verbosity alone.
- [Masking misses aliases or erases colors] -> Global development-audited span rules, over-masking examples, residual-risk reporting and unchanged raw captions.
- [Pilot selection touches development validation folds] -> Disclose this as development preprocessing selection, not an unbiased nested-CV estimate; keep the untouched grouped test for final evaluation. Later trainable vocabulary/embedding fitting remains training-fold-only.
- [Unknown photo lineage and pretrained recognition] -> Keep conservative groups and explicitly acknowledge residual dataset/pretraining overlap; captions are correlated derived representations.
- [Full generation fails or quality degrades] -> Checkpoint/resume and draft coverage; no silent sample loss, policy changes or test-driven model reselection.

## Migration Plan

Planning writes only this change's artifacts. After an explicit apply request, implement infrastructure, synthetic checks and the authorized pilot benchmark; present measured results and stop at selection review. After selection acceptance and explicit full-generation authorization, freeze the policy, run development then test, independently validate and report the corpus. Rollback selects a previous compatible caption release or leaves the current draft incomplete; no raw/image release rollback or mutation is needed. Do not archive curation or this change as a side effect.

## Open Questions

- Which immutable model/processor SHAs and compatible caption dependency versions pass the real Windows smoke tests? Resolve in the planned compatibility task; current model-card examples do not prove compatibility with the installed lock.
- Which required candidate/profile gives sufficient cleaned visual detail at acceptable local cost, and does optional Qwen fit? These are pilot outputs, not assumptions.
- What identifier aliases and review scores arise from actual development captions, and would a separately approved representative view save useful time without unacceptable coverage loss? The benchmark report supplies the evidence before selection/full-generation approval.

## Primary technical references

- [BLIP Base model card](https://huggingface.co/Salesforce/blip-image-captioning-base): image-only/conditional interfaces and GPU precision examples.
- [Florence-2 Base model card](https://huggingface.co/microsoft/Florence-2-base) and [Large model card](https://huggingface.co/microsoft/Florence-2-large): task tokens, model sizes, native processing and revision-specific implementation examples.
- [Qwen2.5-VL 3B model card](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct): local multimodal inputs and resolution/token budget controls. These references inform proposed adapters; they are not measured GridVision benchmark results.


## 10. Instruction-following follow-up: exploration evidence and proposed bounded design

This section supersedes earlier optional-Qwen execution choices for the follow-up only; sections 1–9 retain the rationale/history of the implemented first stage. Full generation is stopped, not accepted. The original model runs, raw captions, v5/v6 outputs, failed cleaning draft and subjective-review repeatability findings remain intact. Evidence indices were read and all 85 original-benchmark entries and all 69 final-quality entries matched their stored SHA-256 values during this exploration. No application code or runtime configuration is changed here.

### Compatibility and exact candidate assets

Metadata/documents were inspected on 12 December 2026 without downloading weights. Qwen's own GGUF model card documents Qwen3-VL CUDA/llama.cpp compatibility. llama.cpp's multimodal documentation lists Qwen2.5-VL and SmolVLM2; the proposed pinned tag also contains Qwen3-VL text and mtmd vision implementations. These establish documented support, not successful execution on this laptop. The GGUF text model alone cannot caption: use its matching `mmproj`, which contains vision encoding/projection assets. Q4_K_M describes the language-model quantization, not an entirely four-bit vision pipeline. Start with F16 vision files to avoid another visual-quantization variable. All three repositories declare Apache-2.0; preserve original/converter provenance and licenses.

| Candidate repository | Immutable revision | Language GGUF bytes | F16 mmproj bytes | Combined GiB |
|---|---|---:|---:|---:|
| `Qwen/Qwen3-VL-4B-Instruct-GGUF` | `1cd86afb9a95c410a6038ab3b40d8b578c892266` | 2497281664 | 836180256 | 3.105 |
| `ggml-org/Qwen2.5-VL-3B-Instruct-GGUF` | `5037fcf163dd95d1e41d1974465f0898ed108ca2` | 1929901056 | 1338428128 | 3.044 |
| `ggml-org/SmolVLM2-2.2B-Instruct-GGUF` | `1bc3c9f74ceafd4c8d4411cc9cf188bba3798f91` | 1112602656 | 872303680 | 1.849 |

Metadata-reported LFS SHA-256 values, to verify against downloaded bytes only after approval:

- Qwen3 text `Qwen3VL-4B-Instruct-Q4_K_M.gguf`: `66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a`; vision `mmproj-Qwen3VL-4B-Instruct-F16.gguf`: `256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331`.
- Qwen2.5 text `Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf`: `d02fe9b69ad8cadbbd228e387667af66612c44bed29ffc8eb1e7caf9ac486c12`; vision `mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf`: `b9160fe9d814d1fadf68395677468534778b39ac33c2e7561b7b218626e60d5e`.
- SmolVLM2 text `SmolVLM2-2.2B-Instruct-Q4_K_M.gguf`: `0cf76814555b8665149075b74ab6b5c1d428ea1d3d01c1918c12012e8d7c9f58`; vision `mmproj-SmolVLM2-2.2B-Instruct-f16.gguf`: `db9a3a1648cab1ebc3af4a2b0c8145dd8faebf6f7dd7b16e7dc1842229f14ac4`.

Original model config revisions inspected: Qwen3 `ebb281ec70b05090aa6165b016eac8ec08e71b17`; Qwen2.5 `66285546d2b821cf421d4f5eb2576359d3770cd3`; SmolVLM2 `be92141c8d0ceb98596a923c308ac2bbb4a7c466`. Conversion repositories do not prove their original training/conversion config is byte-identical to current upstream configs; actual GGUF metadata remains authoritative at load time.

### Resource snapshot and estimates

Read-only checks: RTX 3070 Laptop, driver 576.52; NVIDIA-reported total/used/free 8192/1702/6319 MiB. System RAM visible 33402940 KiB (31.86 GiB), free 15597752 KiB (14.88 GiB). Disk free: C 20734984192 bytes (19.31 GiB), D 66136829952 bytes (61.60 GiB). No llama executables, CMake or nvcc were discovered on PATH; that is not proof none exists elsewhere. Free capacities are point-in-time observations and must be rechecked before a future download/run.

Do not equate quantized file size with runtime VRAM. A planning model is

$$M_{GPU} \approx W_{LLM}+W_{vision}+M_{KV}+M_{vision\ activations}+M_{compute/workspace}+M_{runtime}.$$

For ordinary grouped attention with F16 K/V cache,

$$M_{KV} \approx 2 L H_{KV} d_{head} C s,$$

where C is allocated context including image/prompt/output tokens, s=2 bytes and the leading 2 accounts for K and V. At C=2048: Qwen3 (36 layers, 8 KV heads, head size 128) approximately 288 MiB; Qwen2.5 (36, 2, 128) approximately 72 MiB; Smol's Llama-style text backbone (24, 32, 64) approximately 384 MiB. The Smol estimate uses the backbone/default configuration because its VLM config omits some attention-head fields; verify actual GGUF metadata before treating it as exact. Alignment, padding, backend layout and additional image features can change allocation. Q4 text weights do not imply Q4 KV cache.

| Candidate | Planning incremental GPU range, GiB | Status |
|---|---:|---|
| Qwen3 Q4_K_M + F16 vision | 4.2–5.8 | Plausible; upper bound leaves little headroom at current free VRAM |
| Qwen2.5 Q4_K_M + F16 vision | 3.9–5.4 | Plausible; smaller KV cache, heavier vision assets |
| SmolVLM2 Q4_K_M + F16 vision | 2.8–4.3 | Plausible lighter fallback, quality unknown |

These are conservative engineering allowances for one request, bounded images and 2048 context, **not measured peaks or guarantees**. Vision activations/workspaces are uncertain until actual smoke tests. Target at least 512 MiB remaining dedicated VRAM, inspect actual device use, and reject hidden CPU fallback/shared-memory paging. Qwen's previous 7.51 GB BF16 checkpoint preflight remains a different configuration, not an OOM experiment or evidence against these pairs. Do not compare the publisher's Smol video-memory claim with these single-image GGUF estimates as if they were equivalent workloads.

All three model pairs total approximately 7.997 GiB. Portable release ZIPs add 769299696 bytes (0.716 GiB); allow roughly 2–3 GiB overall for archives/extracted runtime plus small reports. Stage downloads one candidate at a time, avoid duplicate HF/working copies, reserve at least 8 GiB free disk after the projected operation, and verify extraction needs first. C may be tight for all candidates simultaneously. D is an available option only after an explicit asset-location decision; do not write outside the workspace or delete existing Florence assets/evidence automatically. Do not install a toolchain or upgrade the NVIDIA driver as a workaround in this bounded follow-up.

### Separate portable backend

Preferred engine pin: llama.cpp prerelease **b13171**, source commit `88405c1afe4557e6e90e078650d94d61a3a568aa`, published 11 December 2026. Official assets:

- `llama-b13171-bin-win-cuda-12.4-x64.zip`, 377856069 bytes, SHA-256 `eeb76673d161f9711eccc069628d922ed2e21447f9204908a8b51c48bf07207b`.
- `cudart-llama-bin-win-cuda-12.4-x64.zip`, 391443627 bytes, SHA-256 `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6`.

This is a proposed reproducible pin, not an installed or validated runtime. CUDA 12.4 is compatible in principle with driver 576.52 (NVIDIA lists 551.61 for CUDA 12.4 GA). Use a versioned ignored portable directory such as `.tools/llama.cpp/b13171-cuda12.4/`; keep its DLLs process-local and never add them globally or copy them into PyTorch. Its CUDA version need not equal PyTorch's cu126 build because execution is a separate process. Prefer the upstream binaries over building C++/CUDA, installing Docker/WSL/Ollama, WinGet system changes or adding llama-cpp-python to the lock.

After explicit execution approval, first inspect binary version/help/device lists, archive asset hashes and verify a single image through actual CUDA with both text and vision GPU offload. Use `llama-server` bound to 127.0.0.1 and Python standard-library HTTP for repeated requests, one model at a time, one slot/request. Use a CLI only for a compatibility smoke if needed; avoid a process reload for every measured image. Start hidden on Windows and stop the managed server after the model. Never run PyTorch models concurrently.

Reconstruct metadata-free RGB and send lossless image bytes as a data URL with the fixed user instruction and model-native pinned chat template. No source path, filename, IDs, labels, annotations or history in model-facing requests. Reset requests between samples; disable prompt caching for measured uncached comparisons. Reuse existing manifests/checksum/join/cache conventions without building a general model-serving layer. Future config/cache identity must include backend release/binary digests, GGUF+vision hashes, chat template, context, effective offload/compute/cache dtypes, prompt, seed, image policy and output limits; old PyTorch/Flo GGUF outputs are never interchangeable.

Initial profile: temperature 0/greedy, seed 42, max 128 generated tokens, 2048 context, F16 KV cache, one image/request and one slot, full text+vision GPU offload, explicit fit disabled to avoid silently changing context/offload. Token prefill batch/microbatch are separate from image batch size and must be recorded. Bound the external image longest edge to 768 without upscaling or rotating; preserve the frozen crop itself. For Qwen dynamic resolution, propose 128–512 image tokens and record actual counts. Smol uses image splitting/384-size tiles (upstream processor longest edge 1536); do not assume Qwen's token flags control its tiling. Verify effective tile/token counts and the 2048 context fits before scoring. One predeclared technical fallback (smaller supported image budget or CPU vision offload) is allowed only as a separately labeled profile, never hidden inside GPU-only results. If still incompatible, record unsupported and stop that candidate. No quantization/prompt/context grid search or source-build detour.

The Qwen card recommends stochastic settings for general VL use; greedy here is a deliberate controlled caption experiment, not a claim to follow the publisher's optimal recipe. Small contexts and quantization may reduce recognition quality; no candidate is assumed to solve tiny/rotated crops.

### Initial user instruction, unchanged

> Describe only the visible racing car in this image. Focus on dominant and secondary colors, livery patterns, wheels, wings and bodywork. Do not mention team names, driver names, sponsors, logos or racing numbers. Do not speculate about details that are not clearly visible. If a feature is unclear, omit it. Write two concise English sentences.

Keep this exact text for the bounded comparison. Do not add class hints, per-image prompts, examples from class labels or a long reasoning request. Keep raw text and lightly sanitized text separate. Use only control-token/Unicode/whitespace sanitation plus a frozen identifier/number audit; violations remain visible and can fail usability. Do not build another escalating semantic cleaner, replace failures with generic car prose or tune on confirmation/test captions. Record sentence-count compliance and honest abstentions; an abstention is not an informative usable car caption merely because it is safe.

### Bounded stages and prospective gates

These gates are **proposed review defaults**, not measured results or an existing execution authorization. Freeze the stage/sample definitions, rubric and gates before inference. No actual 20/confirmation manifest is created by exploration.

1. Reserve 20 fresh development samples before follow-up evaluation: one per team/source stratum, globally distinct groups and no group shared with the existing pilot. Keep their pixels/captions unopened for policy tuning. Metadata-only feasibility found 3361 development groups outside the current pilot, with at least 42 distinct candidate groups per team/source stratum; a deterministic seed-42 allocation is plausible but not yet selected. Record any overlap with earlier general curation QA honestly: this is fresh to caption-policy selection, not guaranteed never seen in any project activity.
2. Screen both Qwens on the same 20 pilot samples; admit Smol as an alternative if the Qwens are unconvincing/incompatible or as a comparator within the cap. A concrete proposed 20-image index is `1,6,11,20,21,27,31,37,41,48,59,60,69,70,71,78,81,87,91,99`: two/team, 20 distinct groups, 8 folder/12 detection, all nine major Florence failure cases plus v6-empty #37. Resolve these numbers against the immutable pilot IDs and verify counts before freezing. This deliberately difficult subset is not representative of the full population.
3. Before model outputs, record image-only assessability (clear car/limited but describable/insufficient car evidence) with reasons. Proposed promising gate: 20/20 inference successes, useful captions on at least 90% of predeclared assessable crops, no more than 1/20 major subject/geometry error and 4/20 captions with unsupported assertions, mean accuracy at least 2.4/3 and supported detail at least 1.5/3 on assessable crops without falling below matched Florence v6 detail, and zero remaining explicit identifiers/numbers in accepted primary text. Also publish all-image means and useful-caption coverage out of all 20. Appropriate abstention on an unassessable crop is not a major subject error, but it does not count as a usable car description or satisfy future full-corpus coverage. Report raw violation rates even if a fixed filter rejects them. Evaluate omission/abstention separately so an uninformative model cannot win by saying little. Resource feasibility and stable headroom must also pass.
4. Extend at most two promising candidates to the existing 100-image pilot, reusing their first 20 results and generating only the other 80 under the same profile. Evaluate all 100; compare paired saved Florence v5 and v6 outputs on those identical samples without rerunning Florence. Prefer supported discriminative livery/bodywork information and low major errors over output length or speed. On 100, propose useful captions on at least 90% of predeclared assessable crops, at most five major errors, at most 20 unsupported-assertion captions, the same assessable-crop mean-score floors and no identifiers/numbers in accepted text. Preserve total-population coverage and count every abstention/unassessable sample rather than removing it; advancement is not a solution to incomplete full-corpus usable coverage. Failed/omitted rows remain failures; this is a model-screening gate, not permission to claim complete corpus coverage.
5. Provisionally choose one candidate on the 100-image comparison, lock its prompt/light policy/profile, then run it once on the fresh 20-image confirmation set. The same 20-image gate applies. Confirmation cannot rerank models, tune lexicons/prompt or trigger another candidate on that set. On failure, stop and report rather than recycle confirmation into tuning. On success, present the selection recommendation for user review; still no production freeze/full/test generation in this follow-up scope.

Maximum new scored outputs: 3×20 + 2×80 + 20 = **240**, plus explicitly counted smoke/warm-up and at most one technical retry profile per candidate. One prompt, three candidate families, no more than two full pilots and one confirmation attempt. Target a single short benchmark milestone (one working day of engineering/review, not an open-ended caption research project); stop with a no-winner report if none passes. A small confirmation sample cannot prove zero population error: even zero observed major errors does not guarantee acceptable behavior on 18,099 images.

Record per-caption accuracy/detail, major subject/geometry errors separately from any unsupported assertion, raw and retained identifier/number/placeholder rates, nonempty versus visually useful coverage, abstentions, sentence compliance, generic/repeated text and raw/clean lengths. Freeze precise major-error anchors and show image evidence. One reviewer/rubric should re-assess new candidates and saved Florence outputs in the same round, randomized/blinded where practical, because earlier scores were not reliably repeatable. Preserve rater origin and any score changes; never rewrite previous assessments or treat a lexical proxy as semantic truth.

Measure load, warm-up, image encode/prefill, token generation and end-to-end caption latency separately; count cache hits/retries, report median/p95 and project full cost only from actual uncached throughput. Sample NVIDIA total/dedicated used/free and process usage when WDDM exposes it, with idle baseline and sampling interval, and save llama buffer logs. Label process-unavailable memory honestly. PyTorch allocator peaks from old Florence runs and NVIDIA/backend peaks are different metrics; do not present them as directly interchangeable. On a fresh confirmation set only one captioner is run; no Florence rerun is necessary there. Report group/sample counts and uncertainty without claiming an unbiased classification result. Captions remain derived representations; no extra independent observations or assumed fusion benefit.

### Evidence and remaining decisions

Implementation, if later approved, should put concise milestone methodology/results in docs/ and structured manifests, request profiles, raw/clean rows, review notes, CUDA logs, failures, memory/time measurements, charts/contact sheets and hashes in a separate versioned results directory. Preserve all old evidence and citations. No trained classifier, changed image release, new test partition, synthetic human review or retrospective experimental measurements. This exploration records resource/metadata/document evidence only in the change artifacts.

Unresolved: actual CUDA load/vision-encoding success of the proposed portable build; exact encoder workspace/tile counts and peak memory; whether greedy instruction-following remains both accurate and discriminative at Q4; whether the proposed gates and one-day bound are accepted; disk headroom at execution and any approved alternate asset location. No performance number or caption quality score is predicted from model size.

Primary sources checked (pin metadata above; recheck before download):

- [Official Qwen3 GGUF card/files](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/tree/1cd86afb9a95c410a6038ab3b40d8b578c892266).
- [llama.cpp-maintainer Qwen2.5 conversion](https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/tree/5037fcf163dd95d1e41d1974465f0898ed108ca2).
- [llama.cpp-maintainer SmolVLM2 conversion](https://huggingface.co/ggml-org/SmolVLM2-2.2B-Instruct-GGUF/tree/1bc3c9f74ceafd4c8d4411cc9cf188bba3798f91) and [original SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct).
- [Pinned Windows build release](https://github.com/ggml-org/llama.cpp/releases/tag/b13171), [pinned server flags](https://github.com/ggml-org/llama.cpp/blob/b13171/tools/server/README.md), [multimodal architecture](https://github.com/ggml-org/llama.cpp/blob/b13171/docs/multimodal.md), [Qwen3 vision implementation](https://github.com/ggml-org/llama.cpp/blob/b13171/tools/mtmd/models/qwen3vl.cpp).
- [NVIDIA CUDA 12.4 compatibility](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-toolkit-release-notes/index.html).
- [Qwen2.5-VL technical report](https://arxiv.org/abs/2502.13923), [SmolVLM paper linked by the original card](https://arxiv.org/abs/2504.05299). Publisher general benchmark claims are not GridVision measurements.

## 11. Approved downstream discriminative feasibility diagnostic (13 December 2026)

Measured outcome: the 1,000-group diagnostic completed with Qwen3 macro-F1 0.769
and Florence v6 0.660, shuffled controls near chance, and color-only results
0.693/0.596. See `docs/caption-text-feasibility.md` and separate structured evidence.
These are exploratory development results, not a pass of the failed quality gate
or accepted production configuration. The prospective methodology below was fixed
before inference; no numerical classifier/generation settings were tuned afterward.

This user-authorized experiment changes the selection methodology explicitly: visual-quality failures remain failures, while downstream grouped development evidence now tests whether the imperfect derived text is useful. Neither baseline classification accuracy nor this authorization is production acceptance. The old 240-output cap remains the completed group-6A budget; this separate group-6B experiment permits captions for at most 1,000 selected samples per each of the two existing generators, plus explicitly counted warm-ups and bounded technical retries. No new models or dependencies are sought.

Freeze a seed-42 manifest with 100/team and one sample/group globally, distributing each team approximately evenly across the original three folds and alternating sources when available. Resolve scarce team/fold strata first; report infeasibility or source shortfall without borrowing test/confirmation groups. Sampling is a balanced exploratory view, not a replacement dataset or new split. Preserve memberships/checksums. No correctness/coverage-based sample removal, including empty captions. A failed caption maps to an empty feature document and remains in every metric denominator, with its failure status reported.

Reuse the Qwen3 pinned screen profile (native image preprocessing, 128 generated/2,048 context tokens, greedy, seed 42, image batch 1) and Florence pinned 160-token MORE_DETAILED_CAPTION FP16 greedy batch 4 configuration. Existing raw outputs may be reused by matching content and semantic generation/asset identities, recording their original profile/cache provenance rather than pretending they were generated by the new runner. No old evidence/cache writes. New content caches and atomic checkpoints live only in a separate diagnostic results/work directory. Both backends receive only RGB pixels and the fixed instructions.

For Qwen3 only, delete global existing alias/chassis matches, numeric tokens and literal identifier placeholders; normalize whitespace, retain edit evidence and use no class-specific substitutions, invented descriptions or semantic sentence repair. Keep the existing Florence v6 policy unchanged. Audit residual matches, placeholders, numbers, empty/flagged rows, repeated text and example influential features; unknown branding can remain. No iterative feature-driven lexicon tuning. An explicit one-pass shortcut sensitivity diagnostic removes all non-color vocabulary using a predeclared generic color allowlist, with separately refitted training-only features; it does not replace primary captions or become a hyperparameter search.

Use TfidfVectorizer(lowercase=True, ngram_range=(1,2), min_df=2, max_features=10000, sublinear_tf=True) and LogisticRegression(C=1, solver='lbfgs', max_iter=1000, random_state=42) without optimization. For fold f, train on the selected samples in the other two original folds and validate on f. Fit vectorizer and estimator inside each training split; metadata never enters text features. Report convergence and feature dimension, timing, predictions/probabilities, class coefficients and top positive features per class/fold. If every training text is empty, record the failure explicitly rather than fabricate a vocabulary.

Run majority and empirical class-prior DummyClassifier baselines, a seed-42 uniform baseline, and one independently seeded training-label permutation per fold per generator (validation labels stay true). A single permutation is a sanity check, not a p-value. Report accuracy, macro-F1, balanced accuracy, per-class precision/recall/F1/support, raw/row-normalized confusion matrices and fold mean/sample standard deviation, alongside pooled out-of-fold metrics. Scores are development feasibility estimates affected by earlier development model selection, not unbiased final performance or proof of multimodal benefit.

Use paired out-of-fold correctness and confusion patterns, effect size above random/prior and shuffled controls, cross-fold stability, retained coverage and shortcut evidence to make a bounded recommendation. There is no post-hoc hard score gate or new search: a promising diagnostic can justify asking for full generation despite acknowledged caption flaws, but cannot claim the earlier quality gates passed or authorize execution. Save concise docs, structured evidence/configuration/code digests, plots, failures and actual costs. Test/confirmation pixels stay unopened, original release and all earlier indexed evidence unchanged.

## 12. Approved utility-based production decision and final confirmation

This user decision supersedes the earlier requirement to pass group-6A visual gates before production selection; it does not change those gates or complete their failed/deferred conditional tasks. Qwen3 is selected for useful discriminative representations with acknowledged hallucinations, not as a verified perfect captioner. Group 6B supplied the approved selection evidence.

Create an immutable candidate lock before decoding confirmation: copy the feasibility generation profile, full text/vision revision+SHA manifests, b13171 runtime/binary hashes, native template, exact prompt, 128 generated/2,048 context tokens, greedy/seed42, F16 KV/vision, full CUDA text/vision offload, image batch1, prefill512/micro128, longest-edge768 without external upscaling/rotation and Qwen128–512 image tokens. Copy existing alias rules and hash the exact minimal-global-delete-v1 and Cleaner code, request/image-loader/backend code and Python lock. Logging/checkpoint scope may differ without changing semantic generation identity. No model downloads or framework changes.

Run only the previously reserved 20 development sample IDs once, excluding all test images until production acceptance. Save one unscored development warm-up separately. Record actual inference/memory, raw/cleaned text, automatic alias/digit/placeholder audits and genuine agent visual accuracy/detail/unsupported/major-error/identifier notes for all 20. No confirmation-driven tuning, alternate candidate or reranking. All 20 must generate successfully with valid joins and nonempty/nondegenerate cleaned text, no residual known explicit identifiers/numbers/placeholders and no manually identified explicit class/driver/sponsor leakage. Serious failures stop, with partial evidence retained. Visual errors remain reported limitations rather than being relabeled passes of the old gate. The one confirmation run is not task 6A.5's unexecuted visual-gate-selected winner experiment.

After a passing operational confirmation receipt, record production acceptance citing the user's conditional authorization and the fixed candidate/confirmation hashes. Generate every retained development sample first, then test, validating this receipt and all policy identities before any held-out decode. Use one managed CUDA llama process and standard-library loopback requests; reuse the existing image boundary/backend and cleaner. Content-address raw records by crop checksum and exact original semantic generation identity; preserve cache-source references. Scope and writer changes do not authorize semantic changes.

Use atomic per-content records and append-only attempt/measurement records, with a resumable state and final one-row/sample manifest. Validate reused cache profile, crop and raw-response equality before using it. A technical inference failure permits one same-policy retry only; terminal failure, corrupt mapping or surviving explicit identifier stops the run and preserves failed rows, without a new prompt/cleaner or dropped sample. Empty/unusable output is reported and prevents complete-usable-corpus status. Stop on systematic generation failure. No CPU fallback or token/batch change. Capture separate attempt load/warm-up/uncached/cached/wall timing and sampled NVIDIA GPU total/free/delta (not PyTorch peaks).

Before and after the full run, verify the existing raw baseline and frozen release inventories, using read-only checks that may now hash held-out images for authorized integrity purposes. No held-out qualitative selection, plots of test images, classifier evaluation or lexicon editing. Independently reload all 18,099 source/caption joins, group/fold/partition, crop/file/pixel checksums, lock/acceptance/cache identities, raw-response equality and frozen cleaning replay/audit. Report raw/cleaned length distributions, repeated text across groups, automatic usable-proxy versus unknown semantic usability, all failures/retries and actual costs. Keep full release drafts separate from image data; publish completion only after coverage/integrity safeguards pass.

Preserve source/rule/config snapshots, mathematical derived-representation and throughput formulations, model/data references, original failed evidence and genuine new confirmation evidence in separate results/docs. A full corpus can be operationally complete without a claim that every visual assertion is correct or that fusion improves performance. Archive and CNN/LSTM/GRU/fusion remain outside this authorization.
