# EBOMLC integration

## Frozen-checkpoint correction/impurity statistics

```powershell
conda run --no-capture-output --prefix ./venv python -m src.analyze_correction --run-dir outputs/ebomlc_mesh_noise70_50epochs_seed42_resumed --output-dir outputs/ebomlc_correction_impurity_epoch200 --permutations 9999 --bootstraps 2000 --min-pair-count 50 --seed 42
```

The analysis loads the final `latest.ckpt` as primary and the validation-selected
checkpoint as a sensitivity check. Both networks run in evaluation mode with
dropout disabled, once per image. This differs from the online training callback's
stochastic, pre-update minibatch predictions. No optimizer or training operation
is performed. SHA256 checks verify that source labels and checkpoints remain
unchanged.

Primary metrics and confusion matrices use the 44,000 noisy-training images;
clean anchors are excluded, and 5,000 validation images are reported separately.
Matrices distinguish original labels, corrected labels, and the main classifier.
Columns of the original confusion matrix define observed-label impurity (the
wrong-label fraction within each observed label) and mixture entropy. These
groups differ from true-class groups: a positive observed-group correlation does
not imply that every true class benefits from correction.

The primary association is Spearman correlation between observed-label impurity
and repair recall over 10 classes. Class permutations supply small-sample p
values, and class-resampling bootstrap intervals describe uncertainty in that
aggregate relationship. Pair-level tests use joint row/column class permutations
instead of treating confusion cells as independent. Image-level soft-entropy
associations control for true class, permute repair outcomes within class, and
bootstrap images within class. All six association p values receive a BH
adjustment, separately by checkpoint; this is an exploratory single-seed study.

`report.html` contains plots, definitions, limits and links to CSV tables.
`summary.json` preserves every metric and test; per-checkpoint prediction NPZs
allow independent recomputation. Figures are standalone PNGs. The supplied
epoch-200 report found a 7.29 percentage-point net accuracy gain, but substantial
true-class heterogeneity and only a small adjusted image-level entropy effect.

## Continue to 200 epochs with W&B

`experiment=ebomlc_mesh_wandb` retains the stabilized settings and sets a target
of **200 total epochs**. It uses both CSVLogger and Lightning WandbLogger.
Set `WANDB_RUN_ID` to the saved ID in `wandb_continuation.json` or `wandb_run.json`;
`WANDB_API_KEY` supplies authentication. The run uses the `label-noise-consistency`
project and the configured/default entity.

```powershell
$env:WANDB_RUN_ID = "<saved run ID>"
conda run --no-capture-output --prefix ./venv python -m src.train experiment=ebomlc_mesh_wandb ckpt_path="<run directory>/latest.ckpt" hydra.run.dir="<same run directory>"
```

The `WandbArtifactHistory` callback imports only epochs completed in the restored
checkpoint. It imports saved validation/loss/correction metrics, choosing the
latest record for any replayed epoch. The W&B summary records the last logged
epoch, avoiding duplicate imports when the same W&B ID is resumed. One-based
epoch plots live under `epoch/*`; ordinary Lightning step metrics remain present.
W&B identity and URL are written to `wandb_run.json`. Models and source code are
not uploaded by this configuration.

The completed 50-epoch evaluation and checkpoint are preserved under
`continuation_history/epoch_050/`. That evaluation achieved 31.12% on the official
10,000-image clean test split. The continuation resumes the latest epoch-50
checkpoint, keeps clean validation accuracy as the selection metric, and
evaluates the selected checkpoint on the same official clean test split after
epoch 200. This is a second test evaluation, not a newly unseen test set.

## Train on saved mesh-induced CIFAR-10 noise

The `ebomlc_mesh` experiment consumes the **saved hard noisy labels**, without
regenerating corruption or substituting the saved soft labels as optimizer
targets. The main classifier and corrector train from scratch. The contrastive
VAE was used only to generate the noisy annotation artifact.

```powershell
conda run --no-capture-output --prefix ./venv python -m src.train experiment=ebomlc_mesh
```

Defaults are 50 epochs, CPU, full precision, batch size 128, and seed 42. The
classifier is the existing width-16 compact image CNN; the corrector uses flattened
normalized pixels. Optimizer settings remain `configs/model/ebomlc.yaml`, including
constant learning rates. The mesh experiment overrides the main learning rate
to `0.01` and enables `max_grad_norm=5` on the main lookahead gradient and each
final group direction, before momentum and weight decay. Images use the CIFAR-10 mean/std normalization without
augmentation. This is a local integration experiment, not the paper's ResNet-32
benchmark recipe.

`EBOMLCCIFAR10DataModule` (in `src/data/datamodule/ebomlc.py`, configured via
`configs/data/ebomlc_cifar10.yaml`) replaces the removed `ebomlc_artifact.py`
module. It checks that every native official training index is present once and
that clean labels match the official images, caches/reuses per-sample KDE
class-distribution memberships (`soft_labels`, `membership_entropy`,
`entropy_rank`, `class_log_likelihood`), and supports both `selection_mode=random`
and `selection_mode=entropy_rank` with configurable `noise_rate` (`[0, 1]`) or
`flip_percent` (`[0, 100]`), as well as `selection_mode=saved` for exact replay
of pre-saved `noisy_labels`. It reserves **100 clean anchors and 500 validation
images per class** from official training data, leaving **44,000 noisy training
images**. The three subsets are disjoint and stratified by clean class. Clean
targets in noisy batches are diagnostics only. Anchors supply optimization
supervision; validation selects the checkpoint. Loader RNG states are persisted
through Lightning `state_dict` / `load_state_dict`.

The **official 10,000-image CIFAR-10 test split and its original labels** are kept
separate and evaluated only after training, using the checkpoint with the highest
clean validation accuracy. Early stopping is disabled for the requested budget.

Run artifacts include `.hydra/config.yaml`, `data_manifest.json`,
`split_indices.npz`, `csv/version_*/metrics.csv`, per-epoch correction reports,
`epoch_progress.jsonl`, best/last checkpoints, and `training_summary.json`.
Final `test_results.json` contains clean-test accuracy, loss, per-class accuracy,
and confusion counts; `test_predictions.npz` preserves all official test indices
and predictions. `requirements-freeze.txt` records the local runtime.

`latest.ckpt` is an independent recovery checkpoint saved atomically after every
completed epoch, including epochs without a validation improvement. `run_status.json`
records the PID, completed epochs, and running/failed/trained/evaluating/complete
status. Resume a run with `ckpt_path=.../latest.ckpt` and the same output directory.
Optimizer parameter groups are restored from the checkpoint, so changing only
the Hydra learning-rate setting does not override a stored learning rate.

### Numerical failure and repaired resume (2026-11-16)

The original main learning rate of `0.1` became unstable during epoch 25. An
instrumented replay from epoch 22 reproduced the crash at zero-based epoch 24,
batch 83: all closure gradients were finite, but one reached `1.71e24`, and the
float32 squared norm overflowed to infinity. The resulting barrier coefficient
was NaN. Diagnostic JSON is saved under `outputs/ebomlc_debug_resume/`.

The optimizer now accumulates barrier norms and dot products in float64 and
checks closure gradients before creating the temporary lookahead. Norm clipping
is optional; `None` retains the unclipped equations. Regression tests exercise
finite float32 gradients whose squared norm exceeds the float32 range, bounded
lookahead/final directions, and recovery from the latest completed epoch.

The repaired run resumes the existing epoch-22 weights and optimizer buffers
with the main learning rate set to `0.01` and group norm limits set to `5` in a
separate `stabilized_resume.ckpt`. It keeps the original label artifact, disjoint
splits, and 50-epoch target. This is a documented schedule change, not a bitwise
continuation: the old checkpoint did not preserve the private loader RNG streams.
Original progress/configuration and resume provenance are preserved in
`resume_history/` and `resume_provenance.json`. Because E: became full, the resumed
run writes to the local Windows temporary directory on C:, linked from
`outputs/ebomlc_mesh_noise70_50epochs_seed42_resumed/`. The original run and
checkpoint remain on E:. Its `resumed_run_location.txt` records the C: location.

```powershell
conda run --no-capture-output --prefix ./venv python -m pytest tests/test_ebomlc_datamodule.py tests/test_ebomlc.py tests/test_mesh_noise.py
```

This implementation follows Algorithm 2 and equations (8), (11)–(14) in
[Efficient Bilevel Optimization for Meta Label Correction in Noisy Label Learning](https://arxiv.org/abs/2605.17833).
The reference code was reviewed at commit
[`3b273fec4e13f839e55bc8069dc159a2ba0ae49c`](https://github.com/hoanganhknk/EBOMLC/tree/3b273fec4e13f839e55bc8069dc159a2ba0ae49c).

## Optimizer

`src.optim.ebomlc.EBOMLC` subclasses `torch.optim.Optimizer` and owns two disjoint
parameter groups: main-model SGD and meta-model Adam/AMSGrad (or optional SGD).
Momentum, weight decay, learning rates, Adam moments and step counts use the
standard `state_dict` and `load_state_dict` interface. Main weight decay and
momentum apply to the final outer update; the lookahead is plain one-step SGD.

```python
from src.optim.ebomlc import EBOMLC

optimizer = EBOMLC(
    main_model.parameters(),
    corrector.parameters(),
    lr=0.1,
    meta_lr=3e-4,
    delta=0.25,
    xi=0.5,
)
optimizer.zero_grad()
optimizer.step(upper_closure, lower_closure=lower_closure)
```

The closures recompute scalar differentiable losses without calling backward:

- `upper_closure()` computes the clean mixture objective, once per step.
- `lower_closure()` computes noisy soft-label cross entropy, twice per step.

The optimizer calculates ordinary first-order gradients at the original and
temporary lookahead parameters:

```text
w1 = w - inner_lr * grad_w G(w, a)
dQ = grad G(w, a) - grad G(w1, a)
beta = xi * max((delta * ||dQ||² - grad_w F · dQ_w) / (||dQ||² + eps), 0)
direction_w = grad_w F + beta * dQ_w
direction_a = grad_a F + beta * dQ_a
```

The gradient-difference surrogate is evaluated without differentiating through
`w1`; no Hessian or higher-order autograd graph is constructed. The denominator
includes the main and meta parts of `dQ`, while the alignment dot product includes
only the main part, following equation (11). `xi=0` recovers ordinary outer
optimization of the upper objective, which is checked against native PyTorch SGD
and Adam in tests. `inner_lr=None` uses the current main learning rate, including
scheduler changes.

Lookahead parameters are restored before the final update, including on closure
failure. Torch CPU/CUDA random draws are replayed during the second lower
evaluation so dropout does not masquerade as a gradient difference. The Lightning
module also uses cloned buffers for that evaluation, avoiding an additional
BatchNorm running-statistics update. Generic optimizer callers should provide
similarly controlled closures if their models maintain mutable buffers.

Detached diagnostics in `optimizer.last_step` include upper/lower/lookahead losses,
the value gap, scaled barrier coefficient, constraint-gradient norm and alignment.
The Lightning module logs them under `train/`.

## Reference-code review

The reviewed [`step_ebomlc` implementation](https://github.com/hoanganhknk/EBOMLC/blob/3b273fec4e13f839e55bc8069dc159a2ba0ae49c/ebomlc.py#L189)
has several differences from the paper that matter when porting it:

| Area | Reference code | This implementation |
| --- | --- | --- |
| Upper objective | Passes a mixture of raw main logits and meta probabilities to cross entropy. | Defaults to negative log likelihood of a mixture of two categorical probability distributions, interpreting equation (9) as a mixture of predictions. `upper_loss_mode="reference_logits"` retains the repository's upper-loss convention for comparisons. |
| Main update | `update_params(..., deltaonly=True)` returns negative, learning-rate-scaled SGD displacements, which are later assigned to `.grad` and passed through `main_opt.step()` again. | Combines raw first-order descent directions, then applies one outer optimizer step. |
| Lookahead | Main parameters are overwritten with lookahead values and not restored before the final step in `step_ebomlc`. | Restores the original parameters before applying equations (13) and (14). |
| Barrier | The alignment uses the already transformed main upper gradient; non-CIFAR10 runs also transform the constraint gradient separately. | Uses raw main gradients in the equation (11) dot product and the full constraint norm for every dataset. |
| Autograd | Requests `create_graph=True`, then relies on `.data` mutation and detached gradients. | Uses first-order `autograd.grad` calls, safe no-grad copies, and exception-safe restoration. |
| Features | Takes detached features from the current main network, despite the paper describing a frozen feature extractor. | Accepts an explicit frozen `feature_extractor`; the smoke default flattens raw inputs. |

`reference_logits` changes the upper objective only. It does not reproduce the
reference code's displacement transformations or dataset-specific update branch.
The equation tests deliberately distinguish these conventions.

## Lightning and data

`EBOMLCLitModule` uses Lightning manual optimization with one native optimizer.
It accepts a classifier producing logits and a correction network producing
categorical probabilities from `(detached_features, observed_labels)`.
The existing `src/models/components/meta_net.py` is left unchanged and can be
injected if configured to satisfy that correction-network interface.

`EBOMLCDataModule` wraps an existing classification datamodule. It reserves a
seeded random fraction of **training** samples as clean anchors, applies the
configured `LabelNoisedDataset` scheme to the remaining training subset, and
combines the noisy and clean loaders with `max_size_cycle`. Evaluation loaders
remain independent. Clean anchors are optimization data; they are not the
validation split.

The noisy batch contains `(inputs, observed_noisy_labels, diagnostic_clean_labels)`.
The third entry is exposed only to logging. An explicit test changes those
hidden targets while keeping inputs and observed labels fixed and checks that
both models receive identical updates. Real datasets without known clean targets
can instead supply two-entry noisy batches; repair-accuracy diagnostics are then
skipped.

Only single-device, full-precision training is currently integrated. AMP,
multi-device gradient synchronization and gradient accumulation are rejected
explicitly. Both CPU and a single CUDA device are supported. Native learning-rate
schedulers can wrap the optimizer, but the initial Lightning configuration does
not schedule its two parameter groups.

## Correction logger

`src.utils.loggers.ebomlc.EBOMLCLogger` is a Lightning **callback** that sends
metrics through the configured logging backend (CSV, TensorBoard, etc.). Add it
through `callbacks=ebomlc`, independently of the backend selected by `logger`.
It aggregates counts over an epoch before calculating ratios:

| Metric | Definition |
| --- | --- |
| `correction/noisy_accuracy` | Fraction of observed labels already equal to the clean label. |
| `correction/corrected_accuracy` | Fraction of corrected argmax labels equal to the clean label. |
| `correction/accuracy_gain` | Corrected accuracy minus observed-label accuracy. |
| `correction/correction_precision` | Successfully repaired labels divided by all changed labels. |
| `correction/correction_recall` | Successfully repaired labels divided by originally corrupted labels. |
| `correction/clean_retention` | Originally clean labels that remain correct divided by originally clean labels. |
| `correction/false_correction_rate` | Originally clean labels changed to an incorrect class divided by originally clean labels. |
| `correction/change_rate` | Fraction of predicted labels different from the observed label. |

Sample counts and realized corruption rate are also logged. Ratios with no
eligible samples use zero. Counts reflect minibatch visits, including any repeated
samples caused by loader cycling. Reports at `label_correction/epoch_XXXX.json`
include the same metrics, integer confusion counts, and row-normalized confusion
probabilities. Rows are true clean classes; columns are corrected predictions.
These predictions are measured before the corresponding optimizer update.

## Run and validate

Run a four-batch, download-free image smoke test that saves CSV metrics, a model
checkpoint, and a correction report:

```powershell
conda run --no-capture-output --prefix ./venv python -m src.train experiment=ebomlc_smoke
conda run --no-capture-output --prefix ./venv python -m src.train experiment=ebomlc_smoke trainer.accelerator=gpu
```

For small CPU runs, setting `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` avoids
threading overhead on many-core workstations. Synthetic FakeData images exercise
the complete path but provide no evidence of label-repair or benchmark accuracy.

Use the existing CIFAR-10 datamodule and configurable graph noise for experiments:

```powershell
conda run --no-capture-output --prefix ./venv python -m src.train model=ebomlc data=ebomlc_cifar10 callbacks=ebomlc logger=csv trainer.accelerator=gpu
```

To freeze the graph across runs, set
`data.noise_scheme.transition_matrix_path=path/to/transition.npy` and preserve its
class ordering, seed and inference settings. See [label-noise configuration](label_noise.md).

The provided classifier is a small CNN, not the paper's ResNet-32, and the default
correction features are flattened images. The data adapter uses a random anchor
split, not a balanced-per-class split. The existing CIFAR10DataModule concatenates
the official train and test pools before resplitting; this configuration preserves
that existing behavior. Reproducing the paper's accuracy requires its architectures,
feature initialization, balanced anchor selection, official test partition and
training schedule. This integration validates the optimizer and training mechanics.

```powershell
conda run --no-capture-output --prefix ./venv python -m pytest tests/test_ebomlc.py
```
