# Quantized caption benchmark — 12 December 2026

**Decision: no production model is recommended.** All three candidates ran on CUDA,
but none passed the quality gates frozen before inference. Qwen3-VL 4B was the most
promising source of useful visual detail; it is **not qualified for production**.
The approved stop rule was applied: no 100-image extension, confirmation inference,
production freeze or full-corpus run occurred. This is a completed bounded screen,
not a completed selection experiment. Tasks 6A.4–6A.5 remain pending.

Evidence root: `results/caption-gguf/62e1d06b50f79bb4a4dc311b/` (R below).
The authoritative records are `protocol.json`, per-model `screen/`, `reviews/`,
`summary.json` and `independent-validation.json`. Previous benchmark and failed
cleaning experiments remain intact; their 154 indexed files were rehashed unchanged.

Implementation added `gguf_assets.py` (explicit pinned preparation/preflight),
`gguf_pilot.py` (reservation and joins), `gguf.py` (isolated local inference/cache)
and `gguf_review.py` (saved comparisons and review gates) under
`src/gridvision/captions/`. Configuration is `configs/captions-gguf.yaml`; six focused
offline tests are in `tests/test_gguf.py`. Saved-only reporting, plotting and independent
validation scripts are `scripts/report_gguf_benchmark.py`, `plot_gguf_benchmark.py`
and `validate_gguf_benchmark.py`. README, workflow/development docs, Git exclusions
and active OpenSpec task/design status were synchronized. No Python dependencies
were added by this follow-up. Executed adapter/config/script snapshots are in R/source/.

## Method and isolation

Dataset release `2e499524895fae75035d0722` remains 18,099 samples, 4,324 groups,
14,479 development and 3,620 held-out test samples. The original pilot has 100
development samples from distinct groups. Before inference, 20 further development
samples were reserved, one per team/source stratum, from 20 globally distinct groups
outside that pilot. Their pixels remain unopened for this benchmark. Earlier general
curation QA may have encountered them; they are fresh to caption policy selection.

Protocol `029468393daec8e3825df5db` freezes the same failure-enriched screen:
pilot indices 1, 6, 11, 20, 21, 27, 31, 37, 41, 48, 59, 60, 69, 70, 71, 78,
81, 87, 91, 99. These are 20 groups, two samples per team, eight folder-source
and twelve detection-source samples. The subset includes all nine previous major
Florence failures and v6-empty #37; it is deliberately not population-representative.

Image-only assessment of all 100 pilot images was recorded before candidate outputs:
91 were assessable, nine had insufficient car evidence. The screen contains **14
assessable and six insufficient-evidence** crops. Tiny fragments, rotations, two-car
images and component-only crops expose residual dataset limitations. Assessability
does not remove samples from total coverage or excuse unsupported factual claims.

All three models used the exact approved instruction:

> Describe only the visible racing car in this image. Focus on dominant and secondary colors, livery patterns, wheels, wings and bodywork. Do not mention team names, driver names, sponsors, logos or racing numbers. Do not speculate about details that are not clearly visible. If a feature is unclear, omit it. Write two concise English sentences.

Greedy decoding (temperature 0), seed 42, 128 output tokens, 2,048 context tokens,
F16 KV cache, one image/request and one server slot were fixed. Text weights are
Q4_K_M; vision/projector weights are F16. Token prefill batch/microbatch are 512/128,
not image batch sizes. Metadata-free RGB PNG pixels are bounded to longest edge
768 without external enlargement or rotation. Qwen image-token bounds are 128–512;
Smol uses its native 384-size vision processing. Saved logs and usage records show
prompt-token ranges 210–480, 221–575 and 247–497 respectively, including text and
image tokens; no context overflow occurred. These are not separate exact tile counts.

The server is offline and bound to 127.0.0.1; model-native pinned chat templates are
saved in server properties. Their fixed default system text is part of the template.
Requests contain only pixels and the fixed user instruction, without labels,
filenames, paths, EXIF, annotations, groups or conversation history. Raw and lightly
sanitized captions are stored separately. Sanitation normalizes Unicode/control tokens
and whitespace; it does not repair meaning or replace prohibited identifiers.
The previous global lexicon is used for **audit only**, without adding missed aliases.

## Actual quality results

One agent visually reviewed all 60 new captions and 40 saved Florence policy outputs
in the same round, against the corresponding images. These are genuine **agent,
unblinded** assessments, not human ratings or independent multiple-rater validation.
Per-caption notes and evidence-sheet paths are saved. No Florence inference was repeated.

Accuracy/detail use the frozen 0–3 rubric. The following means use the same 14
assessable images; unsupported and major-error counts use **all 20** images.

| Model/policy | Accuracy | Supported detail | Useful /14; /20 | Major errors /20 | Any unsupported assertion /20 | Identifier violations /20 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-VL 4B | 2.43 | 2.36 | 13; 13 | 1 | 12 | 0 observed |
| Qwen2.5-VL 3B | 1.93 | 1.36 | 11; 11 | 1 | 14 | 0 observed |
| SmolVLM2 2.2B | 2.57 | 1.36 | 11; 11 | 1 | 11 | 3 |
| Saved Florence v5 | 1.43 | 2.07 | 1; 1 | 9 | 20 | 9 audit-flagged |
| Saved Florence v6 | 2.00 | 1.36 | 10; 10 | 7 | 12 | 0 identifiers; 1 empty |

“Useful” permits minor inaccuracies but requires a supported visual attribute, no
major error and no identifier/number flags; it is not equivalent to fully supported.
The separate unsupported gate remains binding. The gates require at least 13/14
useful captions, accuracy ≥2.4, detail ≥1.5 and no worse than matched v6, at most
one major error, at most four unsupported captions, complete inference and ≥512 MiB
free GPU headroom. **All three fail the unsupported gate.** Qwen2.5 additionally
fails accuracy, detail and useful coverage; Smol fails detail and useful coverage.

Even on the assessable subset, unsupported-caption counts are Qwen3 6/14,
Qwen2.5 8/14 and Smol 5/14; the failure is not confined to tiny unassessable crops.
All-image accuracy/detail means are Qwen3 1.80/1.65, Qwen2.5 1.35/0.95,
Smol 1.80/0.95, Florence v5 1.00/1.45 and v6 1.50/0.95. All denominators and
rejected rows remain visible. These conservative same-round scores supplement,
and do not overwrite, earlier 100-image assessments.

![Paired screen scores and unsupported assertions](../results/caption-gguf/62e1d06b50f79bb4a4dc311b/figures/screen-quality.png)

Common failures were invented material/part details and confusing tire markings
with colored rims. Qwen3 usually followed the requested two-sentence format and
avoided explicit identities, but described visible carbon fiber or component details
without adequate evidence. The tiny tire crop #27 elicited invented bodywork/wing
geometry in all three. No model abstained appropriately on the insufficient crops.

Smol explicitly output racing numbers 18 (#37) and 9 (#59), and attempted branding
“Chocarik” (#70). The last was caught by visual review, **missed by the frozen
lexicon**, and counted as a manual identifier violation. Zero lexical matches in
Qwen captions does not prove zero population leakage. No quantized output contained
an identifier placeholder; saved Florence v5 placeholders remain visible as shortcuts.

| Output diagnostics | Qwen3 | Qwen2.5 | Smol |
|---|---:|---:|---:|
| Successful HTTP generations | 20/20 | 20/20 | 20/20 |
| Nonempty English outputs | 20/20 | 18/20 | 20/20 |
| Whitespace word count, mean (range) | 35.05 (26–46) | 19.55 (1–31) | 14.20 (9–24) |
| Output tokens, mean (maximum) | 44.15 (58) | 35.45 (128) | 18.10 (29) |
| Two-sentence proxy | 20/20 | 18/20 | 1/20 |
| Exact distinct sanitized texts | 20 | 19 | 20 |

Qwen2.5 outputs #91 and #99 are repeated `G` characters ending at 128 tokens. They
are preserved as unusable failures, not counted as useful English captions. The cause
is unresolved; there was no unquantized or CPU-vision ablation, so quantization,
CUDA and model family cannot be assigned causal blame. No extra inference was spent
diagnosing a candidate that already failed several independent quality gates.
Different text across 20 groups does not establish semantic independence or absence
of generic phrasing; correlated source images remain grouped by the frozen release.

## Real hardware, time and memory

RTX 3070 Laptop, 8,192 MiB, driver **576.52**. Portable llama.cpp **b13171**,
source `88405c1afe4557e6e90e078650d94d61a3a568aa`, reports
**1.1.1-dev**, Clang **22.1.8**, Windows x86_64. Isolated portable CUDA runtime
API reports **12040 = CUDA 12.4**. DLL file-version metadata is retained separately.
The existing environment remains Python **3.12.16**, torch **2.14.1+cu126**,
torchvision **0.29.1+cu126**, framework CUDA **12.6**, transformers **4.49.0**;
no dependency installation, lock edit, toolchain build or driver update was needed.
`pyproject.toml` and `uv.lock` match their pre-follow-up SHA-256 snapshots.

Actual logs confirm 37/37 Qwen text layers and 25/25 Smol text layers offloaded,
with CUDA0 vision backends. F16 KV allocations were 288, 72 and 384 MiB. CPU-mapped
embeddings/host buffers remain normal backend allocations; full layer offload does
not mean every byte lives on the GPU. There were no OOMs or CPU-vision fallbacks.

| Measured quantity | Qwen3 | Qwen2.5 | Smol |
|---|---:|---:|---:|
| Load to ready, seconds | 3.03 | 3.03 | 2.06 |
| 20 uncached requests, seconds | 13.37 | 10.93 | 7.53 |
| Images/second | 1.50 | 1.83 | 2.66 |
| Median / p95 latency, seconds | 0.642 / 0.941 | 0.408 / 1.147 | 0.318 / 0.520 |
| Measured stage wall time, seconds | 23.88 | 21.25 | 15.37 |
| Baseline GPU used, MiB | 2,004 | 1,992 | 2,186 |
| Sampled peak total GPU used, MiB | 5,808 | 5,594 | 4,630 |
| Sampled increment over baseline, MiB | 3,804 | 3,602 | 2,444 |
| Minimum sampled free GPU, MiB | 2,213 | 2,427 | 3,391 |
| 18,099-image inference projection | 3 h 22 min | 2 h 45 min | 1 h 54 min |

Throughput includes decode/request/response/cache-write work inside each request,
but excludes model loading, warm-up, between-request manifest writes, review and
downloads. Stage wall times include startup, warm-up and checkpoint/telemetry overhead.
The extrapolation uses uncached request throughput; it is optimistic for a complete
job and is **not an authorization or prediction of usable corpus coverage**. It also
counts Qwen2.5's failed outputs as processed requests. One image/request was stable;
larger image batching was neither searched nor claimed optimal.

NVIDIA device used/free were sampled every 0.5 seconds, not measured by the PyTorch
allocator. Short peaks can be missed; other Windows processes affect total/delta.
WDDM did not supply a dependable per-process VRAM peak. These numbers must not be
directly equated with the older Florence allocated/reserved-memory figures. Current
host-memory preflight observed 31.86 GiB total, 16.13 GiB available; host process
peak RSS was not instrumented. Encoder/prefill and token-generation timings are
preserved in each response; they do not cleanly separate vision preprocessing from
text prefill, so no fictitious separate encoder measurement is reported.

Assets are on `D:/GridVision-assets/captions-gguf` (7.997 GiB for all three model
pairs). The two runtime ZIPs total 0.716 GiB and remain in the ignored `.tools/`
directory alongside extracted DLLs. Preparation commands took 432.33, 786.17 and
691.72 seconds respectively (download/checksum/extraction work; later candidates
reuse the runtime). A later hardware preflight observed C: 19.46 GiB and D: 55.38
GiB free. Disk and RAM are point-in-time capacities, not peak usage.

Qwen3's first loader check stopped before image inference because low log verbosity
hid the GPU allocation evidence. Its failed-attempt directory is retained. The retry
enabled diagnostic verbosity only and verified CUDA before the first image call.
The runtime also warns that Qwen3 grounding tasks prefer ≥1,024 image tokens; this
caption experiment kept its approved 128–512 budget. No claim is made that changing
that budget would solve the failures. Total execution was **60 scored images plus
three explicitly unscored image warm-ups**, zero confirmation images and zero test
images. Runtime-internal synthetic warm-up is not an additional real-image observation.

## Exact model pins and provenance

| Candidate | Repository revision |
|---|---|
| [Qwen3 official GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/tree/1cd86afb9a95c410a6038ab3b40d8b578c892266) | `1cd86afb9a95c410a6038ab3b40d8b578c892266` |
| [Qwen2.5 maintainer GGUF](https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/tree/5037fcf163dd95d1e41d1974465f0898ed108ca2) | `5037fcf163dd95d1e41d1974465f0898ed108ca2` |
| [Smol maintainer GGUF](https://huggingface.co/ggml-org/SmolVLM2-2.2B-Instruct-GGUF/tree/1bc3c9f74ceafd4c8d4411cc9cf188bba3798f91) | `1bc3c9f74ceafd4c8d4411cc9cf188bba3798f91` |

Matching projectors, every model/archive SHA-256 and exact byte size are in
`configs/captions-gguf.yaml` and R/*/assets.json. Runtime binary hashes, model cards,
licenses (models Apache-2.0; llama.cpp MIT, separate runtime component terms), native
templates and effective server properties are preserved. Model cards were downloaded
at their pinned revisions. No Python remote model code is executed by this backend.

## Representative paired observations

Pilot #31, a teal/black car with yellow striping:

- Qwen3: “The car features a dominant teal and black color scheme with bright yellow
  accent lines along its bodywork. It has large, low-profile wheels with black rims
  and yellow sidewalls, and aerodynamic wings and body panels shaped for high-speed
  performance.” Useful colors and pattern; the sidewall/part specificity is less secure.
- Qwen2.5: “The racing car is predominantly green with black and yellow accents.
  The wheels are black with yellow rims.” The yellow tire marking is assigned to rims.
- Smol: “The car is teal with yellow and white accents.” Supported, but coarse.
- Saved Florence v6 adds a warehouse, metal beams/windows and other cars; the car
  color survives but much text describes background or generic aerodynamics.

See R/images/qwen3-screen/02.jpg, qwen25-screen/02.jpg and smol-screen/02.jpg.
The four indexed sheets per model cover all 20 cases with saved v5/v6 comparisons.
The compact [paired example sheet](../results/caption-gguf/62e1d06b50f79bb4a4dc311b/images/representative-comparison.jpg)
also shows #31 and #71 side by side with their saved captions.
Raw Smol captions begin with a space; cleaned captions remove it without changing
content. Qwen3/Qwen2.5 examples usually remain identical after sanitation. Numbered
Smol outputs and `G` failures remain visible in both raw and sanitized evidence.

## Mathematics, validation and limits

For fixed image x, instruction p, parameters θ and quantization q,

$$P_{\theta,q}(c\mid x,p)=\prod_t P_{\theta,q}(c_t\mid c_{<t},x,p),\qquad
c_t=\arg\max_v P_{\theta,q}(v\mid c_{<t},x,p).$$

With assessable set A, useful coverage is Σᵢ∈A 1[usefulᵢ]/|A|; all-image coverage
uses N=20 instead. Mean rubric scores average the declared population. Unsupported
rate is Σᵢ 1[at least one unsupported assertion]/20, **not an assertion-level rate**.
Projected runtime is T=N/r with measured uncached throughput r. Each screen sample
has a distinct source group, so sample- and group-weighted screen means coincide.
Captions remain derived semantic representations of their images, not additional
independent observations. No classification or fusion advantage was measured.

Independent saved-evidence validation reloads all joins, group separation, frozen
release metadata checksums, adapter/profile/cache identities, raw-response equality,
sanitation replay, runtime fingerprints and the 60/240 output budget. It byte-checks
the 20 selected development crops only and verifies all 154 old evidence files and
the Python lock/project snapshots unchanged. No fresh full raw/crop hash audit was
performed, because it would reopen held-out images. The preceding complete integrity
audit (39,823 raw files and 18,149 frozen files) is preserved unchanged; no raw or
release files were written by this follow-up. There is no confirmation inference
directory or provisional/accepted winner.

Offline CPU suite: 58 passed in 25.26 seconds, six GPU tests deselected. Ruff lint
and format checks passed (46 Python files); strict OpenSpec validation passed all
seven items, including this change. Real CUDA acceptance here
is the three actual vision+text runs above, not mocked GPU success. Ruff and strict
OpenSpec results are saved in R/checks/. The final integration/corpus acceptance task
remains incomplete because no production candidate or corpus was accepted.

The small, failure-enriched subset and single unblinded agent rater prevent an unbiased
population estimate or strong model-family ranking. No human inter-rater agreement,
FP16 ablation, larger-context test, stochastic decoding comparison or long-duration
stability run was performed. Low-resolution/ambiguous samples constrain usable coverage
independently of model quality. Do not silently drop them or relax the gates to create
a winner. The next decision is a review of this bounded failure and the desired scope
of further caption work; no additional model search or cleaner complexity is scheduled.

References: archived dataset/foundation specifications and
[previous benchmark](caption-benchmark.md), [failed cleaning comparison](caption-quality-final.md),
[pinned llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b13171),
[Qwen2.5-VL technical report](https://arxiv.org/abs/2502.13923),
[SmolVLM paper](https://arxiv.org/abs/2504.05299), and the revision-pinned cards above.
The academic PDF remains the primary source for the CNN/RNN/fusion, mathematical
report, documented code and presentation deliverables; caption research remains a
bounded supporting milestone.
