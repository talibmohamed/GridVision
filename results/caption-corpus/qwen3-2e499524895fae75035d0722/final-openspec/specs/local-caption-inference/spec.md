# Spec Delta

## Purpose

Generate image captions locally through a traceable image-only model interface that fits the supported GPU environment and safely resumes interrupted work.

## ADDED Requirements

### Requirement: Metadata-free model inputs
The model-facing interface SHALL receive only decoded image pixels and fixed class-independent instructions or task tokens. Ground-truth labels, sample/source/group IDs, filenames, paths, annotations and partition metadata SHALL NOT become model context. Metadata needed for joins and auditing SHALL remain outside that interface.

#### Scenario: Label-bearing source path
- **WHEN** an image is loaded from a path containing a team name
- **THEN** the model receives its decoded pixels and fixed instruction without the path, label or image metadata

### Requirement: Explicit pinned asset preparation
Model and processor assets SHALL be prepared only by an explicit action, with repository IDs, immutable revisions, relevant licenses, asset identities and any custom code recorded. Imports and default tests SHALL NOT download assets. Once prepared, caption inference SHALL use local assets and SHALL NOT upload images or call a hosted inference service.

#### Scenario: Offline assets missing
- **WHEN** inference requires a model revision that is not locally available
- **THEN** it fails with preparation instructions instead of silently downloading or substituting another revision

### Requirement: Compatible local GPU execution
Required candidates SHALL be verified with actual synchronized CUDA caption generation in the supported locked Windows/Python environment. Device, effective precision and backend SHALL be recorded. CPU fallback or unreported framework replacement SHALL NOT masquerade as GPU compatibility. Optional candidates SHALL have explicit supported, unsupported or untested status.

#### Scenario: GPU or dependency incompatibility
- **WHEN** required CUDA generation cannot execute in the declared environment
- **THEN** the candidate fails visibly with its environment and error evidence rather than reporting success based on import alone

### Requirement: Bounded configurable batch inference
Inference SHALL support configurable batches, image preprocessing and generation limits with one model loaded at a time. GPU-memory failures SHALL preserve completed work and follow a declared bounded retry policy. Effective batch/precision settings and failures SHALL be recorded; semantic generation changes SHALL require a different configuration identity.

#### Scenario: Batch exceeds memory
- **WHEN** a generation batch runs out of GPU memory
- **THEN** unfinished rows are retried under the declared policy or marked failed, successful rows are preserved, and no fabricated fallback caption is emitted

### Requirement: Recoverable content-keyed results
Cached results SHALL be identified by crop content, model/processor revisions and effective inference-policy identity. Resume SHALL reuse only complete validated compatible records and retry missing or failed work without duplicate final rows. Changed prompts, pixels, generation settings or cleaning policy SHALL NOT reuse stale incompatible outputs.

#### Scenario: Interrupted run
- **WHEN** a process stops after some captions have been durably saved
- **THEN** a resumed run recovers those results, detects incomplete records and continues remaining work without silently treating failures as captions

### Requirement: Reproducible inference provenance
Each caption SHALL retain its sample/crop join and checksum, raw model output, prompt/task identity, model/processor revision, preprocessing, generation settings, seed, effective execution profile and result status. Run records SHALL include lock/code identity, actual hardware and determinism limitations. Operational timestamps SHALL NOT determine semantic caption identity.

#### Scenario: Equivalent rerun
- **WHEN** the same crops and frozen policy are used in the same supported environment
- **THEN** caption identities and compatible cache eligibility are stable, with observed output reproducibility and any numerical variation reported rather than guaranteed across environments


### Requirement: Isolated pinned llama.cpp CUDA backend
The follow-up SHALL use a separate pinned portable llama.cpp Windows CUDA process, preserving the Python lock and frameworks. Its manifest SHALL identify engine/runtime binaries, matched GGUF/vision assets, hashes, licenses and execution profile. Before downloads, preflight SHALL check free GPU/host memory and disk and estimate weights, vision, KV and runtime buffers separately. Static support/estimates SHALL NOT be called measured compatibility.

#### Scenario: Quantized model passes static feasibility only
- **WHEN** model metadata and resource estimates indicate a Q4 candidate might fit
- **THEN** its state remains unverified until explicitly authorized asset preparation and actual CUDA image inference succeed; no model/binary is downloaded merely by exploration or import

#### Scenario: Runtime silently changes execution policy
- **WHEN** automatic fitting or fallback would change context, device offload or image policy
- **THEN** the run rejects the hidden change or records a separately declared fallback profile, and never represents CPU/shared-memory execution as verified full GPU inference

### Requirement: External backend retains pixel-only inputs and separate measurements
Loopback requests SHALL contain only sanitized pixels, the fixed prompt and model-native framing, without metadata or history. One model/slot SHALL run at a time. Backend timing/memory reports SHALL separate load, warm-up, uncached inference and cache hits, identify telemetry limitations and distinguish NVIDIA/engine memory from PyTorch peaks. Cache identities SHALL distinguish backend, quantization and preprocessing profiles.

#### Scenario: Saved Florence and quantized results are compared
- **WHEN** a report compares the old PyTorch benchmark with the follow-up
- **THEN** it reuses saved Florence captions, identifies different backend/workload/measurement definitions and preserves original evidence rather than overwriting or fabricating comparable peaks

### Requirement: Scoped diagnostic inference without production acceptance
Diagnostic inference SHALL use only its frozen development manifest, reject test/confirmation groups before decoding, reuse the two pinned generators and preserve the Python lock. Separate artifacts SHALL retain cache origin, actual costs, raw text, failures and recoverable checkpoints. Diagnostic authorization SHALL NOT open failed benchmark gates or permit full-corpus inference.

#### Scenario: Diagnostic request includes a reserved group
- **WHEN** a selected row belongs to any reserved confirmation group or a held-out partition
- **THEN** inference fails before that image is decoded, without changing dataset membership

### Requirement: Accepted identical-policy corpus inference
After successful final confirmation and recorded conditional acceptance, inference SHALL cover every sample of release 2e499524895fae75035d0722, development then held-out test, with the exact locked feasibility policy. Cache reuse SHALL require matching crop checksums and generation identities. Atomic records and retained attempts SHALL support safe resumption; one same-policy technical retry is permitted and terminal failures SHALL stop without hidden substitutions.

#### Scenario: A full run resumes
- **WHEN** valid completed records exist after interruption
- **THEN** compatible outputs are reused with provenance, missing work continues, attempt costs/failures remain preserved and final sample IDs are unique

#### Scenario: Test processing begins
- **WHEN** held-out pixels are requested
- **THEN** fixed candidate, confirmation and acceptance identities are checked before decode and no test evidence changes the policy
