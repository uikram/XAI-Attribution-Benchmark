# Explainable AI for CNN image classification

Six explainability methods compared on the same images, with a measurement of
whether their heatmaps actually describe what the model uses.

Two convolutional networks, 23x apart in size, are trained on a five-class
CIFAR-10 subset. Then Grad-CAM, Grad-CAM++, Integrated Gradients, SHAP, LIME
and RISE are run on the same inputs and scored against each other.

![Six methods on the same images](outputs/comparison_complex_cnn.png)

Rows are test images, columns are methods. The last row is a misclassification:
a cat read as an airplane, where every method puts the weight on the pale
background rather than the animal.

Every number and figure here comes from a run of this code. The commands that
produced them are in "Reproducing the results" below.

## Headline results

Five classes, 5,000 held-out test images, seed 42.

| | Simple CNN | Complex CNN |
|---|---:|---:|
| Parameters | 136,549 | 3,143,941 |
| Accuracy | 0.8000 | **0.8820** |
| Weighted F1 | 0.8004 | **0.8811** |
| Macro ROC AUC | 0.9591 | **0.9846** |
| Macro average precision | 0.8782 | **0.9514** |
| Top-2 accuracy | 0.9398 | **0.9674** |
| Cross-entropy | 0.5305 | **0.3244** |
| Cohen's kappa | 0.7500 | **0.8525** |
| Matthews correlation | 0.7504 | **0.8528** |
| Inference latency | 0.65 ms | 2.39 ms |
| Throughput (batched) | 1,365 img/s | **6,066 img/s** |

The throughput column is not a typo. The small model is *slower* per batch on a
GPU, because at 136 K parameters the kernel launches and host-to-device copies
cost more than the arithmetic. It wins on single-image latency and loses on
throughput.

Per-class recall shows where the extra 3 million parameters go:

| Class | Simple CNN | Complex CNN | Change |
|---|---:|---:|---:|
| Airplane | 0.846 | 0.888 | +0.042 |
| Automobile | 0.894 | 0.994 | +0.100 |
| Bird | 0.669 | 0.802 | +0.133 |
| Cat | 0.777 | 0.819 | +0.042 |
| Deer | 0.814 | 0.907 | +0.093 |

Both models are weakest on Bird and Cat. The errors concentrate in the animal
classes rather than spreading evenly, which the confusion matrices show
directly.

![Confusion matrices](outputs/confusion_matrices_test.png)

![ROC curves](outputs/roc_curves_test.png)

## Which explanation is right?

A heatmap that looks sensible is not evidence that the model relies on the
region it marks. Each method is scored two ways, following the protocol in the
RISE paper.

**Deletion** replaces the highest-ranked pixels with a blurred copy of the
image, step by step, and tracks the target-class probability. A well-localised
map makes it drop early, so lower area under the curve is better.

**Insertion** starts from the blurred image and restores the highest-ranked
pixels. Higher area under the curve is better.

![Faithfulness curves](outputs/faithfulness_complex_cnn.png)

Averaged over 50 test images, Complex CNN:

| Method | Deletion (lower better) | Insertion (higher better) |
|---|---:|---:|
| RISE | **0.477** | **0.821** |
| SHAP | 0.539 | 0.701 |
| Grad-CAM | 0.557 | 0.731 |
| Integrated Gradients | 0.569 | 0.682 |
| Grad-CAM++ | 0.602 | 0.706 |
| LIME | 0.619 | 0.751 |

Three things worth reading off this table.

RISE wins both measures, but partly by construction: it ranks pixels by their
average effect under random masking, which is close to what deletion and
insertion measure. It is the home fixture, not a neutral venue.

Grad-CAM++ scores worse than plain Grad-CAM on both models. That contradicts
its paper, which reports gains on ImageNet-scale networks. The likely reason is
resolution: the target feature map here is 8x8 for the shallow model and 4x4 for
the deep one, which leaves almost nothing for the per-location weighting to act
on.

LIME has the worst deletion score and the second-best insertion score. Its
superpixel maps are piecewise constant, so pixel-level ranking inside a segment
is arbitrary, which hurts deletion more than insertion.

## Cost

Mean seconds per explanation on one RTX A5000:

| Method | Simple CNN | Complex CNN |
|---|---:|---:|
| Grad-CAM++ | 0.004 | 0.005 |
| Grad-CAM | 0.005 | 0.006 |
| Integrated Gradients | 0.029 | 0.027 |
| RISE | 0.039 | 0.072 |
| LIME | 0.111 | 0.127 |
| SHAP | 0.158 | 0.201 |

![Measured runtime](outputs/timing.png)

Grad-CAM needs one forward and one backward pass. RISE at 2,000 masks needs
2,000 forward passes, which the GPU batches away; on 2 CPU cores the same call
took 4.6 seconds, 63x slower. That gap is the practical argument for a CAM
method in a serving path and for RISE or LIME when investigating a handful of
cases offline.

## Methods

| Command name | Method | Output | Gradients |
|---|---|---|---|
| `gradcam` | Grad-CAM | heatmap | yes |
| `gradcam_pp` | Grad-CAM++ | heatmap | yes |
| `integrated_gradients` | Integrated Gradients | signed | yes |
| `shap` | SHAP, expected gradients | signed | yes |
| `lime` | LIME | superpixel | no |
| `rise` | RISE | heatmap | no |

Grad-CAM and Grad-CAM++ are implemented on autograd in one module, sharing
everything but the channel-weighting rule, so a difference in their outputs can
only come from that rule. Integrated Gradients uses Captum and reports its
convergence gap. SHAP uses the `shap` package's `GradientExplainer` over a
background sample drawn from the training split, falling back to Captum's
`GradientShap` and recording which backend ran. LIME fits a local linear model
on superpixel perturbations. RISE averages the target-class score over randomly
masked copies of the input.

All six take an image in `[0, 1]` and return a map on the same grid. That works
because normalisation is folded into a `PixelSpaceModel` wrapper, so a zero
baseline is a black image and every map lines up with what you see.

![LIME superpixels](outputs/lime_segments_complex_cnn.png)

Activation maximisation is also included, synthesising what each network
associates with a class independently of any test image:

![Class prototypes](outputs/class_visualisations.png)

## Models and data

CIFAR-10 restricted to Airplane, Automobile, Bird, Cat and Deer. 32x32 RGB.

| Split | Images | Source | Used for |
|---|---:|---|---|
| train | 22,500 | official train split, minus validation | gradient updates |
| val | 2,500 | stratified 10% of official train split | LR schedule, early stopping, checkpoint choice |
| test | 5,000 | official test split | reported metrics only |

Simple CNN is 2 convolutions and 2 fully connected layers. Complex CNN is 5
convolutions with batch normalisation and dropout, plus 3 fully connected
layers. Both are unchanged from the study this grew out of; a test asserts the
exact parameter counts so a refactor cannot quietly alter them.

Training: Adam at 1e-3, cross-entropy, `ReduceLROnPlateau` on validation loss,
25 epochs, batch 128, random flip and 4-pixel-pad random crop. The checkpoint
kept is the best validation accuracy, not the last epoch. Simple CNN peaked at
epoch 24 with 81.36% validation accuracy, Complex CNN at epoch 25 with 89.60%.

![Training curves](outputs/training_curves.png)

The dataset is downloaded on first use, about 170 MB, and is not in the
repository. The trained checkpoints are, so a fresh clone can evaluate without
training.

## Reproducibility

Seeds for Python, NumPy and PyTorch are fixed before any model or loader
exists. The resolved config is written to `artifacts/resolved_config.yaml` and
the device, seed and library versions go into every report.

The numbers above survived a hardware and version change. The models were
trained on 2 CPU cores under torch 2.9.1; the evaluation and all explanations
were then re-run on an RTX A5000 under torch 2.6.0. Accuracy, F1, ROC AUC and
all twelve faithfulness scores matched to four or more decimal places. Only the
timings changed, which is the point of them.

### What differs from the original notebook

This project began as a single notebook. Two of the changes affect results, not
just layout.

The test split was leaking. The notebook validated every epoch on the official
test split and then reported final accuracy on that same split, so the
learning-rate schedule had already seen the test data. A stratified validation
split is now carved out of the training data and the test split is untouched.
This is why accuracy here sits below the notebook's reported cell outputs:
0.8000 against 0.8216, and 0.8820 against 0.8964. The gap of roughly 1.4 to 2.2
points is the optimism the leak was buying. The figures here are held-out
estimates.

LIME was explaining almost nothing. Its default segmenter, quickshift at
`kernel_size=4`, returns one to three superpixels on a 32x32 image. Measured on
four test images it gave 2, 1, 2 and 2 segments, so the explanation amounted to
"the image matters". The default is now SLIC targeting 24 segments, which gives
18 to 20 on those same images. A test asserts at least 8 so the coarse default
cannot creep back.

## Quickstart

Python 3.10 or newer. GPU optional.

```bash
git clone <your-repository-url> xai-image-classification
cd xai-image-classification

python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install torch torchvision                        # add --index-url https://download.pytorch.org/whl/cpu for CPU-only
pip install -e ".[app,dev]"

xai info               # paths, device, versions, which models are trained
xai prepare-data       # CIFAR-10, ~170 MB, once
xai evaluate           # metrics and figures from the shipped checkpoints
```

Then any of:

```bash
xai explain --model complex_cnn --image photo.jpg   # one image, six methods
xai compare                                         # explanation figures over test instances
xai faithfulness                                    # deletion and insertion scores
xai activation-max                                  # class prototypes
xai train                                           # retrain from scratch
xai all                                             # the whole pipeline
xai app --host 0.0.0.0 --port 7860                  # web interface
pytest -q                                           # 233 tests
```

`xai list-methods` and `xai list-models` print what is registered.

### Web interface

![Prediction panel](outputs/predict_complex_cnn_sample_automobile.png)

Upload an image, see the prediction and class probabilities, tick any subset of
the six methods and compare their maps side by side. A second tab shows the
saved evaluation report and figures. Checkpoints load once at startup. It
refuses to start with no checkpoint and says to run `xai train`.

Gradio has no authentication here. Bind to 127.0.0.1 and tunnel, or put a
reverse proxy in front, if the machine is reachable from the internet.

### Configuration

`configs/default.yaml` holds every tunable value; no path or hyper-parameter is
hard-coded. Override per run, per experiment, or relocate the project:

```bash
xai train --set training.epochs=40 --set data.batch_size=256
xai train --config configs/my-run.yaml
XAI_PROJECT_ROOT=/srv/xai xai evaluate --data /mnt/datasets/cifar10
```

Unknown keys and out-of-range values are rejected when the config loads, naming
the offending key, rather than failing partway through training.
`configs/fast.yaml` is a 3-epoch smoke-test config; its numbers are not
comparable with the default's.

### Deployment

```bash
export XAI_PROJECT_ROOT=/srv/xai MPLBACKEND=Agg
export OMP_NUM_THREADS=4            # CPU only; leave unset on a GPU box
export CUDA_VISIBLE_DEVICES=0       # pin one GPU on a shared machine
```

A systemd unit is in `docs/deploy.md`. For Docker:

```bash
docker compose build
docker compose run --rm xai prepare-data
docker compose run --rm xai evaluate
docker compose up -d                # app on http://localhost:7860
```

`data/`, `artifacts/` and `outputs/` bind-mount from the host. The GPU variant
needs the base image and torch install swapped, as the comment at the bottom of
the Dockerfile describes. The Docker path is written but has not been built and
run; everything else here has.

## Layout

```text
src/xai_imgcls/
├── cli.py, commands.py      argument parsing and one function per subcommand
├── config.py                typed, validated configuration
├── data.py                  class filtering and the stratified split
├── inference.py             image loading, validation, single-image predict
├── paths.py, runtime.py     project layout; seeding and device selection
├── pipeline.py              workflows shared by the CLI and the app
├── reporting.py             Markdown and CSV summaries
├── webapp.py                Gradio interface
├── evaluation/              metrics, every figure, one shared figure style
├── explain/                 base interface, the six methods, faithfulness,
│                            activation maximisation
├── models/                  simple_cnn, complex_cnn, PixelSpaceModel
└── training/                training loop, history, checkpoint I/O

tests/        233 tests, 15 files
configs/      default.yaml, fast.yaml
outputs/      figures, CSVs, Markdown report
artifacts/    checkpoints, metrics, resolved config
notebooks/    the original notebook, unchanged
```

Models and explainers are looked up by name from a registry, so a third
architecture or a seventh method is one class and one registration.

## Tests

233 tests, under 30 seconds, no dataset needed. Tests that do need CIFAR-10 are
marked `needs_dataset` and skip with a message.

Beyond the obvious coverage, the suite checks that both architectures still have
exactly 136,549 and 3,143,941 parameters; that Grad-CAM and Grad-CAM++ disagree
on the same input, which would fail if the ++ rule were dropped; that a
gradient-derived map beats a random map on deletion, so the faithfulness
benchmark responds to explanation quality rather than returning noise; that
activation maximisation raises the logit it maximises; that RISE, LIME and
activation maximisation are bit-identical for a fixed seed; that every figure
function writes a non-empty file and raises a clear error rather than writing a
blank one; and that corrupt images, wrong extensions, empty files, directories,
out-of-range tensors and stale checkpoint formats are each rejected with a
specific message.

## Limitations

At 32x32 the attribution maps have little spatial detail. Enlarged heatmaps look
blocky because a 32x32 map has 1,024 pixels. Grad-CAM's underlying map is
coarser still, 8x8 and 4x4 before upsampling.

A five-class model puts every image into one of those five. There is no
out-of-distribution detection.

Deletion and insertion scores depend on the perturbation. Blurring avoids the
large black regions a zero baseline creates but is still an out-of-distribution
input. Read the scores as a comparison between methods under one protocol, not
as an absolute measure.

SHAP and LIME are sampling estimators and their maps shift with sample size. The
defaults favour runtime over tight convergence. Raise
`explain.shap_num_samples` and `explain.lime_num_samples` before drawing
conclusions from a single map.

Only the last convolution is used as the Grad-CAM target. The code accepts
another layer; no CLI flag exposes it yet.

Activation maximisation without a strong image prior gives high-frequency
patterns rather than recognisable objects. `activation_max.blur_every` adds a
Gaussian prior, off by default.

## References

Selvaraju et al. (2017), Grad-CAM. ICCV.
Chattopadhay et al. (2018), Grad-CAM++. WACV.
Sundararajan et al. (2017), Axiomatic Attribution for Deep Networks. ICML.
Lundberg and Lee (2017), A Unified Approach to Interpreting Model Predictions. NeurIPS.
Ribeiro et al. (2016), Why Should I Trust You? KDD.
Petsiuk et al. (2018), RISE. BMVC.
Simonyan et al. (2014), Deep Inside Convolutional Networks. ICLR Workshop.
Krizhevsky (2009), Learning Multiple Layers of Features from Tiny Images. University of Toronto.

## License

MIT, in `LICENSE`.
