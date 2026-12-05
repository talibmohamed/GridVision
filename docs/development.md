# Development conventions and approved direction

## Academic requirements and decisions

`DeepLearning-Project-2025.pdf` is the primary requirements source. Deliver a
mathematical report, documented reproducible source and final presentation. Explain
convolution, pooling/activations, recurrent gates, cross-entropy/optimization,
concatenation and dense classification. Compare pretrained CNNs, embedding/RNN
models and fusion with tuning, regularization and cross-validation. Describe the
best observed model under stated constraints, not a proven global optimum.

- Ten historical F1 team classes, conditional on sufficient unique curated samples;
  one identified car per sample. Annotation crops do not imply an automatic detector.
- Use `data/raw/F1 Car Teams.v1i.folder` and
  `data/raw/Formula One Car Detection.v3i.yolov8`. Preserve raw contents, source
  URLs/versions, attribution and licensing. Both exports declare CC BY 4.0; retain
  that evidence without asserting independently verified upstream image rights.
- Support boxes and polygons in later curation. Jointly deduplicate/source-group
  both exports before rebuilding all splits; supplied splits and the two sources
  are not independent evaluation sets.
- Initially three grouped development folds and approximately 20% untouched grouped
  test data. Fit learned preprocessing on training folds, select with macro-F1,
  report accuracy and other metrics. Never tune or select caption policies on test data.
- Python 3.12, uv locking, CUDA PyTorch/Torchvision, scikit-learn, Optuna, TensorBoard.
  Compare ResNet18/EfficientNet-B0, GloVe LSTM/GRU and feature-concatenation fusion.
- Benchmark BLIP Base, Florence-2 Base and Florence-2 Large; consider Qwen2.5-VL 3B
  only if hardware permits. Select by quality, visual informativeness, label leakage,
  throughput and GPU memory. No generator or caption masking policy is selected.
  Never feed ground-truth labels or label-bearing paths into caption generation.
- Synthetic captions are derived representations, not independent observations.
  Fusion is not guaranteed to beat unimodal models.

## Approved seven-change roadmap

1. `establish-reproducible-foundation` - current infrastructure only.
2. `curate-team-classification-dataset` - normalize, review, group and split with provenance.
3. `generate-local-image-captions` - benchmark/select before full local generation.
4. `benchmark-image-classifiers` - CNN baselines and fine-tuning.
5. `benchmark-recurrent-text-classifiers` - GloVe LSTM/GRU comparison.
6. `evaluate-concatenation-fusion` - fusion, Optuna tuning, grouped evaluation/ablations.
7. `produce-academic-deliverables` - report and presentation.

Foundation and dataset curation commands are implemented. The curation workflow
is documented in `docs/dataset-curation.md`. Captioner/embedding downloads, caption
generation and training remain later steps.

## Code and experiments

Use the installable `src/gridvision` package. Keep CLI orchestration thin and
configuration, diagnostics, randomness and run lifecycle separate. Prefer type hints,
short docstrings and standard Python logging. Avoid speculative interfaces and
placeholder model modules. Imports must not start work or create outputs.

Run contexts support sequential local experiments. Set seed/policy before CUDA
computation. Strict cuBLAS settings must precede relevant CUDA work; use a fresh
process when changing policies after interactive CUDA use. Record actual backend
flags and process hash seeding, and keep relaxed mode available for exploration.

For future DataLoaders pass `generator=seeded_generator(seed)` and
`worker_init_fn=seed_worker`. PyTorch assigns distinct worker seeds; the initializer
derives Python/NumPy seeds from them. On Windows, use top-level worker callables
and an `if __name__ == '__main__':` entry-point guard. Start with zero workers.

Use focused pytest checks with synthetic tensors/temporary paths. Keep default
tests offline and independent of GPU/data/assets; select real GPU tests explicitly.
Use Ruff lint/format checks. README contains commands. Extensive filesystem matrices,
collision infrastructure, CI services and coverage quotas are unnecessary here.

Keep raw/derived collections, checkpoints, downloaded embeddings, caches and run
outputs out of Git. Version source, YAML, locks, tests, docs, OpenSpec and future
small `data/manifests` records. Raw checksum checks include annotations and metadata.

## OpenSpec

Keep context concise; operational instructions belong in README. Proposals delimit
the roadmap step. Specs describe observable acceptance scenarios. Designs explain
hardware/data/reproducibility trade-offs; tasks include relevant checks. Planning
does not authorize applying a change. The foundation implementation was approved
and archived on 4 December 2026; its requirements are in `openspec/specs/`.
Dataset curation was approved, synchronized and archived on 5 December 2026.
Release `2e499524895fae75035d0722` and its partitions remain frozen.
The later roadmap changes have not started.

Compatibility references:

- [Official PyTorch/CUDA version pairs](https://pytorch.org/get-started/previous-versions/)
- [uv explicit PyTorch sources](https://docs.astral.sh/uv/guides/integration/pytorch/)
- [PyTorch reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)
