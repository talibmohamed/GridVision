# image-classifier-evaluation Specification

## Purpose

Preserve auditable grouped validation results and a concise academic explanation of GridVision's image-classifier comparison without consuming the held-out test set.

## Requirements

### Requirement: Complete validation evidence
Each completed model/fold run SHALL preserve stage/epoch training and validation loss, accuracy, macro-F1 and balanced accuracy, plus best-checkpoint validation predictions, per-class precision/recall/F1/support and count/row-normalized confusion matrices in fixed ten-class order. Predictions SHALL identify sample, group, fold and selected checkpoint. Undefined class metrics SHALL use an explicit recorded convention.

#### Scenario: Reload a best checkpoint
- **WHEN** validation evidence is generated from the selected fold checkpoint
- **THEN** all validation samples appear exactly once, their saved labels/predictions reproduce the reported metrics, and figures can be regenerated from structured records

### Requirement: Grouped architecture comparison
Architecture selection SHALL use the arithmetic mean of three best-checkpoint validation macro-F1 scores, with a predeclared tie rule. Summaries SHALL report fold means and sample standard deviations for accuracy, macro-F1 and balanced accuracy, plus pooled out-of-fold predictions distinguished from fold means. Incomplete runs SHALL NOT be described as a completed comparison or test performance.

#### Scenario: One fold is missing
- **WHEN** five of the six model/fold experiments complete
- **THEN** available results remain visible, the comparison is marked incomplete, and no complete architecture winner is claimed

#### Scenario: Compare two complete architectures
- **WHEN** all six experiments complete
- **THEN** the summary applies the recorded macro-F1 ranking and tie rule using development evidence only, without test inference or refitting on test data

### Requirement: Traceable configuration and hardware costs
Each run SHALL preserve resolved settings, release/manifest identity, class weights, pretrained-weight identity, seeds, determinism, environment/code identity, checkpoint references and trainable-layer policy. It SHALL report total and per-stage trainable parameter counts, measured duration and peak allocated/reserved GPU memory with units and measurement scope. Retries and unavailable measurements SHALL be explicit.

#### Scenario: Memory forces a smaller batch
- **WHEN** the smoke preflight cannot fit batch size 32
- **THEN** the failure, measured memory and agreed smaller common batch are recorded, and no result is relabeled as the original configuration

### Requirement: Concise academic milestone
The milestone SHALL produce one concise report with supporting figures and structured results, explaining convolution, activations, pooling, residual connections, efficient blocks, transfer learning, weighted cross-entropy, AdamW and macro-F1. It SHALL justify choices, describe reproducible commands, measured results, failures, costs and limitations, and cite primary references. It SHALL NOT claim global optimality, test performance or fusion benefit.

#### Scenario: Publish the milestone for review
- **WHEN** benchmark reporting completes
- **THEN** the report links actual configurations, checkpoints, curves, confusion matrices and fold summaries, documents validation-selection bias and data/pretraining limitations, and leaves the change unarchived
