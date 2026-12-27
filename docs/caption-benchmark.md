# GridVision local caption benchmark

**12 December follow-up:** the [complete saved-pilot assessment](caption-quality-final.md) found significant quality problems. The earlier provisional recommendation below is historical; production selection remains unfrozen and full generation has not started.

Milestone: `generate-local-image-captions`, task groups 1-6. **Recommendation only; full dataset and held-out test generation are not approved or executed.** Caption change remains active/unarchived.

Curation was separately approved, synchronized and archived at `2026-12-05-curate-team-classification-dataset`, commit **7ac75f4**. Release `2e499524895fae75035d0722` and all evaluation partitions remain unchanged.

## Methodology and configurations

Frozen pilot `62e1d06b50f79bb4a4dc311b`: **100 development images, 100 conservative groups**, ten per team, five per team/source stratum and 50 per source. Fold coverage 33/37/30. Selection seed 42 favors quality/shape/fold coverage and includes 11 crops with a side below 64 pixels. This is a deliberately difficult balanced pilot, not a population-wide random sample. It overrepresents the small folder source and rare low-quality conditions. No test image was decoded for model/prompt/cleaning selection.

All adapters receive reconstructed RGB pixels plus fixed task instructions; labels/paths/IDs are outside model context. BLIP uses image-only captioning; initial Florence uses `<DETAILED_CAPTION>`. Initial profiles are FP16, greedy (`do_sample=false`, `num_beams=1`), 96 new tokens and revision-pinned native preprocessing. Three models run separately with one warm-up, a common 12-image batch-size probe (1/2/4), and an uncached 100-image run. GPU synchronization, loading time, per-batch durations/tokens and allocated/reserved peaks are recorded. Best tested batches are selected from these three sizes; no global optimality claim is made.

We additionally tested Florence Large `<MORE_DETAILED_CAPTION>` at 96 and 160 tokens on exactly the same 100 images. The 96-token richer profile hit the cap on 81/100 outputs; 160 reduced that to 5/100. These are separate preserved experiments, not silently replaced baseline results. There are 500 saved caption rows from five profiles over 100 unique images, plus separately measured probes, warm-ups and smoke checks.

## Exact environment and model revisions

Windows; Python 3.12.16; RTX 3070 Laptop, 8,191.5 MiB; driver 576.52; framework CUDA runtime 12.6. CUDA tensor verification passed. Exact installed dependencies:

| Package | Version |
|---|---|
| gridvision | 0.1.0 |
| torch | 2.14.1+cu126 |
| torchvision | 0.29.1+cu126 |
| transformers | 4.49.0 |
| timm | 1.0.15 |
| einops | 0.8.1 |
| safetensors | 0.8.0 |
| huggingface-hub | 0.36.2 |
| tokenizers | 0.21.4 |
| numpy | 2.5.5 |
| pillow | 13.0.0 |
| pytest | 9.2.0 |
| ruff | 0.17.6 |

The caption extra extends the lock while preserving the original CUDA framework pair. Models and processors load offline from immutable snapshots; original licenses and custom-code hashes are in `assets.json`. Florence uses the pinned official custom implementation with eager attention; no FlashAttention, quantization or CPU offload was added.

| Model | Immutable revision | License metadata |
|---|---|---|
| blip-base | `82a37760796d32b1411fe092ab5d4e227313294b` | bsd-3-clause |
| florence-base | `5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac` | mit |
| florence-large | `21a599d414c4d928c9032694c424fb94458e3594` | mit |

Optional Qwen2.5-VL 3B revision `66285546d2b821cf421d4f5eb2576359d3770cd3` was **skipped at preflight**: official BF16 checkpoint bytes 7,509,245,952 exceeded measured free GPU bytes 7,463,763,968, before activations/KV/cache. No Qwen weights/inference/OOM experiment is claimed. Its immutable index digest and actual memory query are preserved.

## Measured performance

All five profiles generated **100/100** pilot rows. No real OOM occurred. Values below are measured uncached 100-image throughput; loading and cache hits are excluded. Peak allocated/reserved memory includes the measured probes, not driver/display memory.

| Profile | Best tested batch | Images/s | Allocated / reserved MiB | Estimated 18,099 images |
|---|---:|---:|---:|---:|
| blip-base | 4 | 11.431 | 589.1 / 622.0 | 26.4 min |
| florence-base | 1 | 2.477 | 1087.6 / 1292.0 | 121.8 min |
| florence-large | 4 | 3.306 | 2728.2 / 3110.0 | 91.2 min |
| florence-large-more-detailed | 4 | 2.532 | 2728.2 / 3126.0 | 119.1 min |
| florence-large-more-detailed-160 | 4 | 1.975 | 2728.2 / 3128.0 | 152.7 min |

The full-dataset times are projections $T\approx N/r$, not executed workloads. Native resolutions, output lengths, GPU clock/thermal state and the balanced pilot differ from the full population. Allow additional startup, IO, retry and quality-check time. Each `benchmark.json` retains probe rates and measured load times; per-batch evidence is in `measurements.jsonl`. Timing values from the original runs were preserved after the later high-resolution instrumentation fix.

## Visual quality and identifier findings

All **300 baseline captions** received genuine agent image-based assessments. A further **20 matched richer-profile captions**, one per class/source, received assessment. Zero human reviews/approvals were fabricated. Ratings were not blinded or independently replicated. Accuracy and supported visual detail use the design/workflow 0-3 rubric. Raw and cleaned accuracy are distinct. “Unsupported” includes incorrect facts and claims not established by the crop, including events, driver identities, expressions, engine properties and inferred context; it is broader than a proven-false-fact rate.

| Baseline (n=100 each) | Raw accuracy | Cleaned accuracy | Supported detail | Raw unsupported | Cleaned unsupported | Generic cleaned |
|---|---:|---:|---:|---:|---:|---:|
| blip-base | 1.91 | 2.14 | 0.32 | 49/100 | 32/100 | 93/100 |
| florence-base | 1.65 | 1.93 | 0.95 | 86/100 | 69/100 | 53/100 |
| florence-large | 1.57 | 1.98 | 0.81 | 90/100 | 70/100 | 60/100 |

For a fair richer-profile comparison, all four means below use the **same 20** images:

| Matched profile | Cleaned accuracy | Supported detail | Unsupported |
|---|---:|---:|---:|
| blip-base | 2.05 | 0.15 | 8/20 |
| florence-base | 1.80 | 0.90 | 15/20 |
| florence-large | 2.10 | 0.80 | 12/20 |
| florence-large-more-detailed-160 | 2.10 | 2.25 | 16/20 |

The richer profile materially increases visual detail (2.25 versus 0.80 for Large baseline on the matched set), while mean cleaned accuracy stays 2.10. **16/20 richer captions still have an unsupported statement**, often a minor context/component assertion but sometimes a major wrong scene. Thus this recommendation favors informative visual text, not factual perfection. The richer profile was generated on 100 images, but its semantic scores are for the explicitly identified 20-image subset; no 100-image rating is invented.

| Baseline | Raw captions with identifiers | Known identifier spans after cleaning | Usable cleaned-text proxy | Unique cleaned texts |
|---|---:|---:|---:|---:|
| blip-base | 42/100 | 0 | 93/100 | 82/100 |
| florence-base | 67/100 | 0 | 100/100 | 99/100 |
| florence-large | 70/100 | 0 | 100/100 | 99/100 |

The richer/160 profile has identifiers in 61/100 raw captions and zero remaining matches under the known frozen-candidate rules after cleaning. These checks are lexical proxies: unrecognized spellings, racing numbers, livery/color and placeholder structure can still reveal identity. All 500 raw captions/model outputs were checked unchanged against the original inference cache. Primary cleaned text never receives the true class as an input.

Cross-group similar-text pairs (bigram Jaccard ≥0.8) number 63/3/1 for BLIP/Base/Large. These diagnose genericity rather than image duplication. With one pilot image per source group, within-group caption correlation cannot be estimated.

## Observations and representative examples

- BLIP is fast but largely says “new car” or “race car on a track”, sometimes repeating Williams or inventing race results. Seven cleaned rows are unusable under the word-content proxy; generation success does not equal usable/informative text.
- Detailed-task Florence often invents drivers, championships, event text and chassis names. Removing names does not repair false weather, classes, intent or locations. For example, tiny car crops become flowers, pandas or people; rotated crops become crashes, toys or crane lifts.
- Richer Florence more consistently describes livery, low body shape, wings and tires. It also invents rooflines, tire tread, limb positions or scene details. Low pixel information remains a limit; the crop release was not changed to hide it.
- Some frozen folder samples contain multi-car/composite artwork. This observed limitation is reported rather than silently recropping, relabeling or changing partitions.

Example 56, same white/red/blue/black car, illustrates baseline differences:

![Pilot example 56](../results/caption-benchmark/62e1d06b50f79bb4a4dc311b/images/example-056.png)

- **blip-base:** the new formula car for gtp
- **florence-base:** The image shows a white and red race car driving down a race track, with a wall in the background. The car is on the road, and the driver is visible in the cockpit.
- **florence-large:** The image shows a white, red, blue and black sports car driving down a race track with a wall in the background. The car is adorned with text and numbers, suggesting it is a racing car.

Richer-profile example 41 (red car, grass and spectators):

**Raw:** The image shows a red Ferrari Formula One car on a race track. The car is in motion, with the driver wearing a white helmet and driving on the track. It has the Ferrari logo on the side and the word "Santander" written on the front. The track is surrounded by a grassy area and there are spectators in the background. The image appears to have been taken during a Formula One race.

**Cleaned:** The image shows a red [identifier] Formula One car on a race track. The car is in motion, with the driver wearing a white helmet and driving on the track. It has the [identifier] logo on the side and the word "[identifier]" written on the front. The track is surrounded by a grassy area and there are spectators in the background. The image appears to have been taken during a Formula One race.

The immutable raw evidence retains decoder padding as originally returned; display examples omit those control tokens for readability. Cleaned captions remove them through the declared policy. Full baseline contact sheets and richer matched QA sheets retain image/row IDs.

![Benchmark summary](../results/caption-benchmark/62e1d06b50f79bb4a4dc311b/images/benchmark-summary.png)

## Recommendation and representative-dataset analysis

**Provisional recommendation:** original Microsoft Florence-2 Large, `<MORE_DETAILED_CAPTION>`, greedy FP16/eager inference, native 768×768 processor, `max_new_tokens=160`, best-tested batch 4 (bounded OOM halving), seed 42 and global cleaning policy v5. It supplies substantially richer visual evidence than the baseline tasks at a measured projection of **152.7 minutes** for 18,099 images, plus overhead. Five outputs still reach the cap. This is recorded as `proposed_not_accepted`; no full/test selection was frozen.

Factual reliability is not high enough to call these expert descriptions or ground truth. Approving full generation would explicitly accept these documented limitations. Additional development-only filtering/quality policy work is an option for discussion, not silently implemented here. No classifier result or expected fusion gain enters selection.

A deterministic development-only group/class representative view contains **4,924** instead of **14,479** samples (about **66% fewer**). It can save inference/experiment time but loses within-group viewpoints and gives some multi-class groups several representatives. It has not been adopted. No test group was sampled to choose that policy; a reduced experimental view requires separate approval and consistent image/text/fusion populations.

## Tests, integrity and academic evidence

- Offline regression suite: **49 passed** (6 GPU cases deselected; 26.16 seconds). Caption tests cover metadata isolation, deterministic pilot/group quotas, cleaner aliases/visual words, OOM/interruption, cache invalidation/reuse, policy acceptance, synthetic corpus resume and independent crop corruption rejection.
- Actual separately selected caption CUDA tests: **3 passed**; hardware diagnostic CUDA tensor execution passed. Warnings are preserved: upstream deprecated TorchScript usage and irrelevant beam-only early-stopping defaults during greedy decoding.
- Ruff lint/format checks passed. Strict OpenSpec validation: **7 passed, 0 failed**. The final evidence index records file SHA-256 digests.
- Independent strict pilot validation passed for both Florence baselines and richer/160 (100 each). BLIP strict usable-text validation fails on seven rows, an explicit quality outcome retained in logs rather than suppressed.
- **All 39,823 raw files unchanged**: no additions/removals/size/SHA changes. **All 18,149 frozen release files unchanged**, including all crop/manifest/provenance/report bytes and partitions.
- No held-out captions or full-dataset captions were generated. No classifier training, weights fine-tuning, embeddings, accepted selection or caption archive occurred. Deferred tasks remain unchecked.

Artifacts: `results/caption-benchmark/62e1d06b50f79bb4a4dc311b/` contains pinned assets/dependencies/config/lock metadata, all five profile tables/raw-cleaned rows/batch timings, 320 actual reviews, failures, hardware/Qwen preflight, source integrity, performance CSV/JSON, recommendation and figures. Crops/model assets/raw caches are not copied into versionable results; generated figures are ignored by Git. Plotting used an isolated Matplotlib 3.10.8 runtime, with its versions recorded separately from inference.

The pipeline mathematics, score definitions and reproducible commands are in `docs/caption-workflow.md`. Captions are derived representations, not extra independent observations. One pilot image per source group makes pilot sample/group-weighted means equal; repeated captions across groups indicate genericity, not permission to merge image groups. Model pretraining overlap, unknown photo lineage, subjective ratings, label/crop imperfections and deliberate pilot oversampling remain scientific limitations. Later learned text preprocessing must be fitted on training folds only; fusion benefit remains an empirical question.

## References

- `DeepLearning-Project-2025.pdf`, pages 2-3: custom synthetic datasets, CNN/embedding-RNN comparison, concatenation, cross-validation and mathematical deliverables.
- [BLIP paper](https://arxiv.org/abs/2201.12086) and [official Base model card](https://huggingface.co/Salesforce/blip-image-captioning-base).
- [Florence-2 paper](https://arxiv.org/abs/2311.06242), [official Base](https://huggingface.co/microsoft/Florence-2-base) and [official Large](https://huggingface.co/microsoft/Florence-2-large) cards, with exact revisions above.
- [Official optional Qwen card](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct); its index/memory preflight is evidence, not an executed caption benchmark.
- Both Roboflow source readmes/URLs, versions and declared CC BY 4.0 evidence are preserved in `dataset-sources.json`; upstream image rights are not independently verified.
