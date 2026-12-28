# Image-only CNN milestone

Completed 28 December 2026 at 02:38:25 UTC: **six of six real CUDA experiments**.
**EfficientNet-B0 is selected**, with mean development macro-F1 **0.9653 ± 0.0051**.
All 3,620 held-out images remain untouched. The user approved the completed benchmark
and EfficientNet-B0 selection on 28 December 2026. Specifications are synchronized;
the change is archived at
`openspec/changes/archive/2026-12-28-benchmark-image-classifiers/`.
Roadmap step 4 implements the CNN part of `DeepLearning-Project-2025.pdf`.

## Data and experiment protocol

Use frozen release `2e499524895fae75035d0722`: 14,479 development crops and
three original grouped folds. The 3,620 held-out images are never opened, hashed,
decoded or inferred upon. Metadata checks validate partition/group separation;
development crops alone receive content integrity checks. Captions are unused.
Classes retain the release order: Alfa Romeo, AlphaTauri, Alpine, Aston Martin,
Ferrari, Haas, McLaren, Mercedes, Red Bull, Williams.

Six independent experiments pair two ImageNet-pretrained architectures with each
of the three validation folds. A fold trains on the other two development folds.
The paired seed is `42 + fold`; architectures consume random numbers differently.
All six share the smoke-selected feasible batch size. Default batch 32, zero loader
workers and four CPU tensor threads suit the Windows presentation environment.

Both weight enums are explicitly `IMAGENET1K_V1`. Validation uses their native
resize-to-256/center-crop-to-224 presets; ResNet uses bilinear and EfficientNet
bicubic interpolation, with ImageNet mean `(0.485, 0.456, 0.406)` and standard
deviation `(0.229, 0.224, 0.225)`. Training uses random resized crop to 224,
scale 0.85–1.0, ratio 0.9–1.1 and horizontal flip probability 0.5. No color jitter,
grayscale or hue changes alter livery colors. Cropping can remove useful details.

## Architectures and optimization

ResNet18 uses a 7×7 stem, max pooling, then four stages of two residual basic
blocks with 64, 128, 256 and 512 channels, followed by global average pooling.
It replaces `fc` with `Linear(512, 10)` (5,130 head parameters). EfficientNet-B0 retains classifier
dropout and replaces its last layer with `Linear(1280, 10)` (12,810 head parameters). The first stage trains
only the head. The second restores the best head and trains the head plus ResNet
`layer4` or EfficientNet `features[6:]`. Earlier parameters and all BatchNorm running
statistics remain frozen. Counts are measured from actual model parameters.

| Setting | Head | Upper-layer fine-tuning |
|---|---|---|
| Epoch limit | 15 | 15 |
| Head learning rate | 0.001 | 0.0001 |
| Upper CNN learning rate | frozen | 0.00001 |
| Optimizer | AdamW | AdamW |
| Weight decay | 0.0001 | 0.0001 |
| Patience / minimum improvement | 3 / 0.0001 macro-F1 | 3 / 0.0001 macro-F1 |

CUDA autocast uses float16 with gradient scaling (initial scale 1,024). The first
EfficientNet fine-tuning smoke overflowed at the framework default scale 65,536;
that failed attempt is retained and both models are rechecked with the lower scale.
This changes numerical scaling, not the loss or learning rates. Raw logits enter cross-entropy;
softmax is used only when saving class probabilities. Save a best checkpoint on
every strictly improved macro-F1. Reset patience only for an improvement larger
than 0.0001 over the last significant improvement. Counters reset per stage. The
overall fold checkpoint maximizes validation macro-F1 across both stages, preferring
the earlier stage/epoch on exact ties. Fine-tuning cannot erase a better head result.

For training-fold class count `n_c` and total `N`, set `w_c = N/(10 n_c)`.
No validation/test counts fit these weights. Keep the naturally imbalanced validation
distribution, use unweighted classification metrics and do not delete or oversample
examples to balance classes. Missing classes block training.

## Mathematics for the presentation

A convolution computes local shared features:

\[
z_{o,i,j}=b_o+\sum_c\sum_u\sum_v K_{o,c,u,v}x_{c,i+u,j+v}.
\]

Convolution learns color, edge and increasingly semantic patterns with far fewer
weights than a dense operation over all pixels. ReLU is `max(0,z)`; EfficientNet
uses SiLU, `z sigmoid(z)`. Spatial max pooling retains a local maximum, while global
average pooling maps feature channel `c` to `h_c = (HW)^-1 sum_ij z_cij`. The ten
logits are `a = Wh + b`. Transfer learning reuses ImageNet features, first adapting
the classifier and then allowing upper semantic features to change gently.

ResNet's residual block computes `y = ReLU(F(x) + S(x))`, where `S` is identity or
a dimension-matching projection. The shortcut provides a direct gradient path.
ResNet18 uses basic blocks with two 3×3 convolutions. EfficientNet-B0 uses expanded
pointwise channels, depthwise spatial convolution, squeeze-excitation channel gates
and pointwise projection in its MBConv blocks, with residual connections when shapes
permit. A depthwise kernel uses roughly `k²C` spatial weights versus `k²CC_out`
for a standard convolution. Squeeze-excitation pools each channel and learns sigmoid
gates to rescale it. EfficientNet's original family scales depth, width and resolution;
this comparison fixes the B0 model at 224, rather than performing scaling research.

For logits `a`, `p_c = exp(a_c)/sum_k exp(a_k)`. Weighted batch cross-entropy is

\[
L=-\frac{\sum_i w_{y_i}\log p_{i,y_i}}{\sum_i w_{y_i}}.
\]

Epoch loss uses the summed numerator and target-weight denominator over all batches,
not an unweighted mean of batch means. AdamW accumulates first/second gradient
moments `m_t = β₁m_(t-1)+(1-β₁)g_t`, `v_t = β₂v_(t-1)+(1-β₂)g_t²`, bias-corrects
them, and updates `θ <- (1-ηλ)θ - η m_hat/(sqrt(v_hat)+ε)`. Weight decay is separate
from gradient moments. The standard AdamW defaults are beta `(0.9, 0.999)` and epsilon `1e-8`. Small upper-layer learning rates limit destructive changes
to pretrained features. Mixed precision reduces activation memory; scaling reduces
float16 gradient underflow, with gradients checked for finite values.

Class precision is `TP/(TP+FP)`, recall is `TP/(TP+FN)` and F1 is
`2PR/(P+R)`. Macro-F1 averages ten class F1 values equally; accuracy counts all correct
predictions divided by sample count, while balanced accuracy averages class recall.
Undefined class metrics use zero, with all ten labels explicitly retained. Report
per-class support and count/row-normalized confusion matrices. For fold metric `m_f`,
the mean is `sum_f m_f / 3`; sample standard deviation is
`sqrt(sum_f (m_f-mean)²/2)`. Pooled out-of-fold metrics are separate quantities.

Rank architectures by mean validation macro-F1; scores within 0.0001 tie and prefer
fewer total parameters, then architecture name. Selection uses development evidence
only. This establishes the best observed baseline under this protocol, not a global
optimum or final held-out accuracy.

## Execution and recovery

From the project directory in PowerShell:

```powershell
.venv/Scripts/python.exe -m gridvision images smoke
./scripts/start_image_benchmark.ps1
# Follow progress without Codex calls/tokens:
$launch = Get-Content results/image-classifiers/baseline-v1/latest-launch.json | ConvertFrom-Json
Get-Content -LiteralPath $launch.progress_log -Tail 30 -Wait
# Ctrl+C stops monitoring only. After an interrupted training process has exited:
./scripts/start_image_benchmark.ps1 -Resume
# Regenerate metrics and figures from saved predictions:
.venv/Scripts/python.exe -m gridvision images report
```

The smoke runs both stages for both models with two deliberate checkpoint/resume
boundaries on small class-covering development subsets. It checks finite loss and
gradients, frozen weights/statistics and ten-class outputs; the fine-tuning pass also
tests the common batch size. Preflight records free disk, actual checkpoint bytes,
memory and extrapolated epoch/max-training duration before launching six sequential
runs. Small-subset estimates exclude downloads/checkpoint overhead and may differ
from laptop sustained throughput; early stopping may shorten training.

Atomic `last.pt` saves model, optimizer, scaler, stage, epoch, patience/best scores,
history, random and loader states after every completed epoch. `best-head.pt` and
`best-finetune.pt` preserve stage winners. Resume rejects incompatible code, weights,
lock, recipe, release or fold. It repeats an unfinished epoch, linking the new runtime
record to its predecessor. Trusted local checkpoints are loaded with full state.
Abrupt process death can leave status `running`; it never establishes completion.

Evidence is in `results/image-classifiers/baseline-v1/`: preflight, index, launch
records, per-fold configuration/history/results/predictions/checkpoints, learning
curves and confusion matrices, plus `summary.json` and `fold-results.csv`.
Checkpoints and verbose per-sample exports stay local/ignored; small summaries,
source/configuration/lock and this report remain reviewable. TensorBoard and environment
records live in `runs/`. GPU peaks are allocator allocated/reserved MiB, not whole-device
usage. Epoch times synchronize CUDA and include input loading, optimization and
validation; wall duration also includes checkpoint/log/report overhead. Download/setup
time and repeated failed/interrupted work are recorded separately.

## Results

Three grouped validation folds, **mean ± sample standard deviation** (fractions, not percentages):

| Architecture | Accuracy | Macro-F1 (selection) | Balanced accuracy |
|---|---:|---:|---:|
| ResNet18 | 0.9499 ± 0.0062 | 0.9394 ± 0.0049 | 0.9362 ± 0.0045 |
| EfficientNet-B0 | 0.9697 ± 0.0033 | 0.9653 ± 0.0051 | 0.9644 ± 0.0044 |

EfficientNet-B0 improves mean macro-F1 by **2.59 percentage points** and uses
**64.0% fewer parameters**. The predeclared tie rule is unnecessary. These are
development selection estimates; they are not final test results.

| Architecture / fold | Head epochs | Fine-tuning epochs | Selected fine-tuning epoch | Accuracy | Macro-F1 | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|
| ResNet18 / 0 | 15 | 7 | 4 | 0.9474 | 0.9384 | 0.9354 |
| ResNet18 / 1 | 14 | 12 | 9 | 0.9569 | 0.9448 | 0.9409 |
| ResNet18 / 2 | 13 | 5 | 2 | 0.9453 | 0.9351 | 0.9321 |
| EfficientNet-B0 / 0 | 13 | 9 | 9 | 0.9681 | 0.9641 | 0.9620 |
| EfficientNet-B0 / 1 | 14 | 10 | 7 | 0.9675 | 0.9609 | 0.9618 |
| EfficientNet-B0 / 2 | 13 | 11 | 8 | 0.9735 | 0.9709 | 0.9695 |

All six selected checkpoints come from fine-tuning, rather than the head-only stage.
Mean best head-only versus best fine-tuning macro-F1 was resnet18: 0.9022 → 0.9394; efficientnet-b0: 0.9414 → 0.9653.
These stage comparisons reuse validation for selection and are not independent ablations.

Pooled out-of-fold macro-F1 is resnet18 **0.9394**, efficientnet-b0 **0.9653**.
Each architecture has exactly one saved validation prediction for every one of the
14,479 development samples. Pooled scores are distinguished from fold means.

EfficientNet-B0 pooled per-class evidence:

| Team | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| alfaromeo | 0.9469 | 0.9610 | 0.9539 | 538 |
| alphatauri | 0.9442 | 0.9677 | 0.9558 | 1085 |
| alpine | 0.9763 | 0.9494 | 0.9627 | 1086 |
| astonmartin | 0.9546 | 0.9253 | 0.9397 | 455 |
| ferrari | 0.9765 | 0.9722 | 0.9743 | 2303 |
| haas | 0.9829 | 0.9707 | 0.9768 | 1126 |
| mclaren | 0.9685 | 0.9821 | 0.9752 | 2286 |
| mercedes | 0.9712 | 0.9784 | 0.9748 | 2549 |
| redbull | 0.9750 | 0.9641 | 0.9695 | 2146 |
| williams | 0.9671 | 0.9735 | 0.9703 | 905 |

Aston Martin has the lowest pooled recall (0.9253; support 455), despite class
weighting. Its recall is 0.8681 for ResNet18. Errors remain class-dependent; overall
accuracy alone would hide this imbalance.

### Measured resource costs

| Architecture | Total parameters | Head trainable | Fine-tuning trainable | Training + validation | Peak allocated / reserved MiB |
|---|---:|---:|---:|---:|---:|
| ResNet18 | 11,181,642 | 5,130 | 8,398,858 | 2.23 h | 390.3 / 456.0 |
| EfficientNet-B0 | 4,020,358 | 12,810 | 3,168,550 | 2.54 h | 342.7 / 412.0 |

The independent six-run process took **4.86 hours wall time**; synchronized
training/validation epoch time totals **4.78 hours** across **136 epochs**.
Wall time additionally includes checkpointing, final checkpoint validation, logging
and figure generation. GPU peaks describe this process's PyTorch allocator, not
whole-device usage. The target was the NVIDIA GeForce RTX 3070 Laptop GPU.

Batch **32** passed both staged CUDA smoke/resume checks. Before full launch,
**6.27 GiB** remained free against a **3 GiB** planned additional budget plus **1 GiB**
reserve. The warmed smoke extrapolation was **101–129 seconds/epoch** and **5.81 h**
at all stage limits; the cold-inclusive estimate was 15.40 h because cuDNN startup
cost was multiplied by subset extrapolation. Both estimates are retained in
[timing-estimate.json](../results/image-classifiers/baseline-v1/timing-estimate.json).
Early stopping shortened the actual run. Setup/download time is outside the measured
training wall time; no invented total setup duration is reported.

The first sandboxed official-weight download was blocked before training. The first
EfficientNet fine-tuning smoke overflowed at AMP scale 65,536. Both failed attempts
remain preserved; lowering the initial scale to 1,024 passed fresh checks for both
models. **No full-training failure or resume was needed.** Resume was deliberately
verified in both CUDA smoke stages and by exact deterministic CPU continuation tests.

### Supporting figures and reproducibility

Training curves are online batch metrics with augmentation/dropout while parameters
are updated; validation uses deterministic preprocessing and evaluation mode. The
training/validation gap grows during fine-tuning, supporting early stopping and
retention of an earlier checkpoint.

![ResNet18 fold 0 learning curves](../results/image-classifiers/baseline-v1/resnet18/fold-0/figures/learning-curves.png)

![EfficientNet-B0 fold 0 learning curves](../results/image-classifiers/baseline-v1/efficientnet-b0/fold-0/figures/learning-curves.png)

![EfficientNet-B0 pooled confusion matrices](../results/image-classifiers/baseline-v1/efficientnet-b0/figures/confusion-matrices.png)

All six curve pairs and all fold/pooled count/normalized matrices are under each
model’s `figures/` directory. Small structured evidence:

- [Summary: fold means/SD, pooled metrics and selection](../results/image-classifiers/baseline-v1/summary.json).
- [Six fold results (CSV)](../results/image-classifiers/baseline-v1/fold-results.csv).
- [Stage counts, scores and durations](../results/image-classifiers/baseline-v1/stage-summary.json).
- [Checkpoint paths, sizes and checksums](../results/image-classifiers/baseline-v1/checkpoint-index.json).
- [Final identity and integrity validation](../results/image-classifiers/baseline-v1/final-validation.json).
- [Implementation verification and preserved failures](../results/image-classifiers/baseline-v1/implementation-validation.json).

Independent verification reloaded all **six selected checkpoints**, checked all
**18 checkpoint files** (1.03 GiB total), recomputed training-only
class weights, verified code/lock/pretrained-weight identities and native run
metadata/TensorBoard, and confirmed every frozen release metadata checksum remained
unchanged. Saved predictions independently reconstruct every reported metric. No
held-out image was opened or used for validation. **76 offline tests passed** after completion (six legacy GPU tests were separately
deselected; the real CUDA smoke/full runs provide the hardware evidence). Ruff lint
and formatting passed. Exact outcomes are recorded in structured verification.

## Limitations

Validation is reused for early stopping, checkpoint and architecture selection, so
development scores are optimistic selection estimates. Three overlapping-training
folds and one seed do not give independent confidence intervals. Conservative groups
are imperfect proxies for independent photographs; residual variants or adjacent video
frames can remain correlated. Natural class imbalance, small/truncated/ambiguous
car crops, historical liveries, color shortcuts, unknown ImageNet pretraining overlap,
and source/style shifts limit generalization. Center/random crops may discard team
cues; frozen BatchNorm limits adaptation. Relaxed CUDA resume is not guaranteed
bitwise identical across hardware/versions. No test, text-RNN or fusion conclusion
is supported by this image-only milestone.

## Primary references

- [He et al., Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).
- [Tan and Le, EfficientNet](https://proceedings.mlr.press/v97/tan19a.html).
- [Loshchilov and Hutter, Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101).
- [Torchvision ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
  and [EfficientNet-B0 weights/transforms](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html).
