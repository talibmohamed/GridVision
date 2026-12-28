# Tasks

Implementation starts only after a subsequent explicit apply request. Preserve the frozen dataset/captions and do not access held-out images.

## 1. Data and pretrained models

- [x] 1.1 Add validated image configuration and a development-only crop dataset using the existing release, mapping and grouped folds; document settings in README and verify synthetic tests reject leaking/stale manifests, exclude test images before loading and compute class weights from training labels only.
- [x] 1.2 Add the two explicit pretrained model branches, ten-class heads, model-specific transforms and staged layer policies; document the recipe and verify output shape, deterministic validation, intended trainable counts and unchanged frozen parameters/BatchNorm statistics with offline synthetic tests.

## 2. Training and recovery

- [x] 2.1 Implement ordinary two-stage CUDA AMP/AdamW loops, weighted cross-entropy, macro-F1 early stopping and best-head-to-fine-tune transition; verify weighted loss accounting, gradients, stopping and overall best-checkpoint retention using focused small-model tests, and record the conventions in the milestone report draft.
- [x] 2.2 Add thin smoke/train commands, atomic epoch/best checkpoints, compatible resume, run linkage and persistent batch/epoch progress; document independent PowerShell launch/resume commands and verify interrupted versus uninterrupted deterministic CPU continuity, stage-transition recovery and incompatible-resume rejection.

## 3. Evaluation and evidence

- [x] 3.1 Implement saved histories/predictions, per-class metrics, matrices, curves, fold mean/sample-standard-deviation summaries, ranking and measured time/VRAM/parameter records; verify metrics from known predictions, incomplete-run behavior and figure regeneration, and document outputs in the report draft. If required, add Matplotlib through uv and verify locked installation.

## 4. GPU execution and milestone

- [x] 4.1 Run relevant offline tests and Ruff checks, prepare only the two official CNN weights, and smoke both models on development subsets on the RTX 3070 through both stages and reload/resume; preserve finite-loss/gradient checks, batch-32 fine-tuning preflight and any common-batch fallback evidence. Full runs remain blocked until both smoke checks pass.
- [x] 4.2 Launch and complete six sequential independent model/fold experiments with the frozen recipe and common feasible batch; preserve configurations, logs, checkpoints and failures, resume interruptions as needed, and verify all six completed records and exactly one out-of-fold prediction per development sample per architecture without test inference.
- [x] 4.3 Finish `docs/image-classifiers.md` with mathematical explanations, primary references, actual comparison/selection, costs, failures, limitations and linked figures/structured summaries; recompute metrics from saved predictions, verify frozen manifests/provenance remain unchanged using metadata-only checks, rerun relevant integration checks, and leave all evidence and the unarchived change ready for review.

## Workflow follow-up

- Stop before archiving; await the user's review of implementation and experimental evidence.
