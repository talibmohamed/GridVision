# Proposal

## Why

The curated image-caption corpus is complete, but GridVision has no neural image baseline. Roadmap step 4 compares two pretrained CNNs on the frozen grouped development folds, providing explainable experimental evidence for the assignment's image-processing milestone and later multimodal comparisons.

## What Changes

- Add readable image-only ResNet18 and EfficientNet-B0 training using ten-class heads followed by upper-layer fine-tuning, standard PyTorch loops, weighted cross-entropy, AdamW, CUDA mixed precision and early stopping.
- Reuse release `2e499524895fae75035d0722`: all 14,479 development samples across the same three grouped folds; keep all 3,620 held-out samples outside training, validation and image inspection.
- Add model-specific pretrained preprocessing, mild training-only spatial augmentation, explicit fold-only class weights, saved configurations and resumable automatic checkpoints.
- Gate six sequential model/fold experiments on a small RTX 3070 smoke test, then support independent execution with progress logs and recoverable failures.
- Preserve curves, predictions, class metrics, confusion matrices, fold statistics, parameter counts, measured duration/VRAM and one concise mathematical milestone report.
- Exclude RNNs, caption changes, fusion, extensive hyperparameter search, final test evaluation and archiving.

## Capabilities

### New Capabilities

- `image-classifier-training`: Development-only pretrained CNN training, staged fine-tuning, comparable grouped experiments and interruption recovery.
- `image-classifier-evaluation`: Reproducible validation evidence, architecture selection and academic milestone reporting.

### Modified Capabilities

None. Existing release isolation, runtime, reproducibility and repository-hygiene requirements remain applicable without changes.

## Impact

Add a small `src/gridvision/images/` package, thin CLI commands, `configs/images.yaml` and focused tests. Reuse existing configuration, run context, seed helpers, manifest utilities and scikit-learn metrics. Official Torchvision image weights will be cached locally during apply; captions and frozen datasets remain unchanged. Version the milestone report and small structured summaries; keep checkpoints, per-sample outputs and run artifacts in ignored storage. Use the locked environment; add a plotting dependency only if necessary through normal uv declaration/locking. Planning produces artifacts only; implementation and real GPU execution require a subsequent apply request, and the change remains unarchived for review.
