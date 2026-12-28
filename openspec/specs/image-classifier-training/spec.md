# image-classifier-training Specification

## Purpose

Train explainable pretrained image classifiers on GridVision's frozen development folds while preserving evaluation boundaries and recoverable experimental evidence.

## Requirements

### Requirement: Frozen development-only inputs
Training SHALL use the frozen ten-class crop release and existing three grouped development folds without changing labels, groups or membership. Fold training SHALL use the other two development folds. Test images and captions SHALL NOT be opened, inferred upon or used for fitting or selection. Raw data, curated artifacts and provenance SHALL remain unchanged.

#### Scenario: Select a validation fold
- **WHEN** fold 1 is requested
- **THEN** development folds 0 and 2 supply training, fold 1 supplies validation, and all test rows are excluded before image loading

#### Scenario: Incompatible or leaking input
- **WHEN** release identity, class mapping, manifest integrity or group separation fails validation
- **THEN** training fails before optimization and identifies the incompatible evidence without rebuilding splits

### Requirement: Comparable pretrained image classifiers
The benchmark SHALL compare independently initialized pretrained ResNet18 and EfficientNet-B0 with ten-class heads on identical fold memberships and a recorded shared seed policy. Inputs SHALL be 224 by 224 with each weight version's normalization and interpolation. Validation preprocessing SHALL be deterministic; training-only augmentation SHALL preserve team colors.

#### Scenario: Prepare both architectures
- **WHEN** the six model/fold experiments are configured
- **THEN** each identifies its pretrained weights and transforms, produces ten logits per image, and uses no text features or evaluation-time randomness

### Requirement: Two-stage optimization and imbalance policy
Each fold SHALL train the head first, then fine-tune declared upper CNN layers for at most 15 epochs per stage, using weighted cross-entropy, AdamW, CUDA mixed precision and validation macro-F1 early stopping. Class weights SHALL use training-fold counts only. Initial batch size SHALL be 32; memory-driven reductions SHALL be recorded and applied consistently to both architectures.

#### Scenario: Advance to fine-tuning
- **WHEN** head training reaches its stopping rule
- **THEN** fine-tuning starts from the best head checkpoint with the documented upper layers trainable, and stage histories and best checkpoints remain available

#### Scenario: Compute imbalance weights
- **WHEN** a fold starts
- **THEN** its saved weights depend only on that fold's training labels, with no validation/test fitting, balancing by deletion or silent sample removal

### Requirement: GPU smoke gate and independent execution
Full experiments SHALL start only after both architectures pass a small development-only CUDA smoke test exercising both stages, validation and checkpoint reload/resume. Training SHALL support independent sequential execution with persistent batch/epoch progress, completion/failure status and nonzero failure exit. Missing CUDA SHALL fail without silent CPU fallback.

#### Scenario: Smoke test fails
- **WHEN** a model has nonfinite loss, invalid gradients, a memory failure or unsuccessful checkpoint recovery
- **THEN** the failure and configuration are preserved and full training remains blocked until a corrected smoke run passes

#### Scenario: Training is detached from chat
- **WHEN** the independent benchmark process is launched after a successful smoke gate
- **THEN** it continues without conversational polling and exposes progress through logs and run records

### Requirement: Compatible checkpoint recovery
Training SHALL atomically save latest epoch and best validation checkpoints with model, optimizer, mixed-precision, stage, epoch, early-stopping, random-generator and data-order state plus input/configuration identities. Resume SHALL continue from the last completed epoch, reject incompatible settings and preserve earlier history. Abrupt termination SHALL NOT be reported as completion.

#### Scenario: Interrupted epoch
- **WHEN** training stops during an epoch and resumes from its latest compatible checkpoint
- **THEN** it repeats only unfinished work from the previous completed epoch boundary, retaining earlier metrics and the best checkpoint

#### Scenario: Resume uses another fold
- **WHEN** a checkpoint is supplied with mismatching model, fold, release, weight or training settings
- **THEN** resume is rejected before optimization and existing artifacts remain intact
