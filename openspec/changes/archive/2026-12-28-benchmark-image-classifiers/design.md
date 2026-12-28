# Design

## Context

See `proposal.md` for motivation. The professor's `DeepLearning-Project-2025.pdf` requires pretrained CNN preprocessing, upper-layer fine-tuning, architecture comparison, cross-validation and mathematical explanation. This change delivers that image milestone; later roadmap changes address recurrent models, fusion and broader optimization.

Release `2e499524895fae75035d0722` has 18,099 crops, 14,479 development samples, 3,620 test samples and three frozen folds. `samples.jsonl` already records `sample_id`, `class_id`, `crop_file`, checksums, `group_id`, `partition` and `fold`; `release.json` records its artifact root. Retained class imbalance is 5.60:1. Caption completion is recorded in `docs/caption-corpus.md`; image classifiers need no caption reads. Existing `runtime.py`, `reproducibility.py`, configuration and manifest utilities are reusable. Target hardware is Windows, RTX 3070 Laptop GPU, 8 GiB VRAM.

## Goals / Non-Goals

**Goals:** Keep the entire deep learning path explainable: a dataset, two explicit model branches, ordinary train/evaluate loops and simple metric/plot functions. Make six comparable model/fold experiments recoverable and auditable.

**Non-Goals:** No trainer framework, registries, factories, experiment service, automatic hyperparameter search, distributed execution or full-development refit. Scope exclusions are in the proposal.

## Decisions

### Small implementation using existing helpers

Use a small `images/` package with data, training and reporting modules, a validated image-settings section and `configs/images.yaml`. Add thin `gridvision images smoke`, `train` and `report` commands; training can select a single model/fold or run the fixed six-run sequence. Reuse run contexts, standard logging, TensorBoard, seed helpers and JSON utilities. Use scikit-learn metrics. Use Matplotlib for saved curves/matrices if absent, adding it through uv and updating the lock deliberately. This is simpler to teach and inspect than Lightning, model registries or a generic experiment engine.

### Freeze inputs and transformations

Check release status/identity and manifest digests, class mapping and group/parent/duplicate separation using metadata. Reading test membership metadata is permitted solely to exclude it and check separation; never invoke a validator that decodes/hashes test images. Filter to development before constructing datasets. Resolve crops from the frozen release artifact root, check development crop integrity, and fail on missing/corrupt images rather than dropping samples. Reuse all original folds, including earlier caption-diagnostic development groups; those diagnostics did not create an image holdout. Never regenerate splits or compute dataset normalization.

Pin `ResNet18_Weights.IMAGENET1K_V1` and `EfficientNet_B0_Weights.IMAGENET1K_V1`; record enum, source and cached-file checksum. The installed Torchvision definitions specify 224 crops; EfficientNet uses bicubic interpolation, ResNet uses its preset default. Validation uses each weight enum's deterministic transform, including resize, center crop and ImageNet mean/std. Training uses mild random resized crop to 224 (scale 0.85–1.0, ratio 0.9–1.1), horizontal flip with probability 0.5 and the same normalization/interpolation. No hue/saturation jitter, grayscale or channel alteration: livery colors matter. Crop truncation is a documented limitation, not a reason to tune from test images. Unrestricted color augmentation and aggressive crops were rejected for this task.

### Explicit two-stage recipe

Replace ResNet `fc` with `Linear(512, 10)`; replace EfficientNet's last classifier linear with `Linear(1280, 10)`, retaining its standard dropout. Each model/fold starts from pretrained weights and a fresh seeded head, never another fold's checkpoint.

| Setting | Head stage | Fine-tuning stage |
|---|---|---|
| Trainable parameters | New classifier | Classifier plus ResNet `layer4`, or EfficientNet `features[6:]` |
| AdamW learning rates | Head 1e-3 | Head 1e-4; upper CNN 1e-5 |
| Weight decay | 1e-4 | 1e-4 |
| Maximum epochs | 15 | 15 |
| Early stopping | Patience 3, minimum improvement 1e-4 macro-F1 | Same, counter reset |

Use raw logits with cross-entropy, no explicit softmax before loss, no LR scheduler and no additional search. Set frozen backbone modules to evaluation mode during head training. During fine-tuning leave frozen modules and all BatchNorm running statistics frozen; enable training behavior only in selected upper layers and the classifier. This avoids silent backbone drift and unstable small-batch BatchNorm. Verify actual trainable counts and gradients.

For training-fold class count `n_c` and total `N`, set `w_c = N / (10 n_c)`. Save counts/weights; missing classes fail. Use weighted cross-entropy for optimization and validation loss with the same training-derived weights; report dataset loss as total weighted negative log likelihood divided by total target weight. Metrics remain unweighted. This preserves natural evaluation prevalence and avoids combining oversampling with weighting.

Restore the best head checkpoint before creating the fine-tuning optimizer. Save best checkpoints for both stages; select the overall fold checkpoint by validation macro-F1 across both stages, keeping the head if fine-tuning degrades it. Exact checkpoint-score ties favor the earlier stage/epoch. Patience uses the stated minimum improvement, while checkpoint saving retains any strict score improvement; record both rules explicitly. Early stopping is on macro-F1, never test results.

### Smoke gate, resource budget and execution

Start batch size 32, workers 0, pinned memory, seeded generator/worker helpers, CUDA autocast float16 and gradient scaling. Standard-library periodic batch progress plus epoch logs and TensorBoard suffice. Execute one GPU run at a time.

Smoke both architectures on deterministic, class-covering subsets of one fold (up to 160 training/80 validation development samples), exercising a head epoch, a fine-tuning epoch, validation, checkpoint reload and resumed training. Check finite loss, ten logits, finite gradients in intended layers, frozen layers unchanged and saved-state continuity. Separately preflight batch 32 through both fine-tuning models. If memory fails, preserve the failure and try a common batch 16 then 8; freeze the first feasible common size for all six runs before full experiments. Stop if none fits. Do not select settings by smoke accuracy or present smoke metrics as benchmark results.

Launch the six-run command as a hidden independent Windows process with redirected logs and recorded PID/output path, keeping progress and checkpoints on disk. Training is independent of chat; report only smoke outcome, significant failures and final completion. Downloads are limited to the two official CNN weights after apply. Do not infer completion from process launch.

### Epoch-boundary recovery

Atomically replace `last.pt` after each completed epoch and save `best-head.pt`, `best-finetune.pt` and the selected checkpoint reference. Store model, optimizer and scaler state, stage/next epoch, patience/best scores, complete metric history, Python/NumPy/CPU/CUDA RNG states and DataLoader generator state. Epoch-boundary resume with workers 0 avoids mid-batch cursor machinery; interrupted epoch work is repeated. Include resolved recipe, model/weight identity, release/manifest identity, fold/class order and implementation identity. Reject incompatible resumes; operational log destinations may differ. Checkpoints are trusted local files.

Give resumed invocations a new run context linked to their predecessor, continuing benchmark history without duplicate epochs. The benchmark index records pending/running/failed/completed folds and skips only verified completed runs. Record stage transition checkpoints so restart cannot silently reset a fine-tuning optimizer. A killed process may leave stale running status; reconcile against checkpoint and process evidence rather than marking it successful.

### Evidence and selection

Store under `results/image-classifiers/<benchmark-id>/`: resolved configuration, run index, histories, checkpoint references, fold metrics, predictions and figures; large outputs/checkpoints stay ignored. Preserve small JSON/CSV summaries and `docs/image-classifiers.md` in version control. Reuse recorded seed 42 plus fold index for paired initialization/data-order policy, documenting that architectures consume randomness differently.

Compute ten-class metrics with explicit labels and `zero_division=0`. Save validation probabilities/predictions for the overall best checkpoint, count and row-normalized matrices, per-class precision/recall/F1/support, and all stage loss/metric curves. Aggregate three fold means and sample standard deviations (`ddof=1`); distinguish pooled out-of-fold metrics. Rank mean macro-F1; differences at most 1e-4 are ties resolved by fewer total parameters, then architecture name. Missing folds keep the comparison incomplete.

Measure synchronized training/validation elapsed time per stage/fold, total wall time separately from downloads/setup, and CUDA peak allocated/reserved MiB reset per stage. Include checkpoint/reporting time scope, interrupted/repeated work and total versus trainable parameters. Do not describe allocator memory as whole-device usage.

The single milestone report links figures/configurations/checkpoints and explains convolution, pooling/activations, residual additions, depthwise/inverted bottleneck blocks and squeeze-excitation, transfer learning, softmax/weighted cross-entropy, AdamW and macro-F1. Cite primary architecture papers and official APIs. Discuss validation reuse for stopping/selection, three-fold uncertainty, one seed, conservative imperfect grouping, imbalance, historical labels, crop/augmentation limitations and unknown ImageNet overlap. Results are observed development performance, not independent test estimates or global optima.

## Risks / Trade-offs

- [8 GiB memory and laptop throughput] -> Smoke the trainable stage, share a feasible batch, use AMP and sequential runs; report measured costs without promising runtime.
- [Validation selection optimism and correlated samples] -> Preserve grouped folds, label scores as development estimates and reserve all held-out evaluation for a later milestone.
- [Relaxed-mode numerical differences on resume] -> Restore all state, test deterministic CPU continuity and document hardware/version limits; do not promise bitwise relaxed CUDA replay.
- [Overengineering academic code] -> Keep direct model branches and ordinary loops; restrict infrastructure to existing helpers and epoch checkpoints.

## Migration Plan

Additive implementation after explicit apply authorization. Verify offline tests and real smoke before independent full runs, then regenerate evidence and the report. Preserve failed attempts. Existing releases/captions remain untouched; rollback removes only new code/configuration while retaining measured evidence. Stop with tasks/evidence ready for review; do not sync/archive this change automatically.
