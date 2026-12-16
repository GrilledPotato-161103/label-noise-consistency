# Frozen ImageNet ResNet-18 EBOMLC training

`experiment=ebomlc_resnet18_wandb` starts a fresh 200-epoch run on the local GPU,
using the existing 70% noisy artifact and the same seed-42 disjoint splits.
The 1,000 clean anchors, 5,000 validation samples, and 44,000 noisy training
samples remain separate; the official 10,000-image test split is unchanged.

The ResNet-18 encoder uses torchvision `IMAGENET1K_V1` weights. All encoder
parameters and BatchNorm statistics stay frozen. Only the 512-to-10 linear
classifier and feature/label correction MLP enter the EBOMLC optimizer.
Both heads consume the same frozen 512-dimensional pooled features.

Preprocessing reverses the existing CIFAR normalization, resizes the entire
square image to 224 pixels, and applies ImageNet normalization. Resize and crop
sizes are both 224, so no image border is discarded and CAM overlays align with
the full original image. See the [torchvision weights documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18).

Frozen features are computed once on the selected GPU. A memory-mapped cache
records exact encoder/preprocessing and input-image hashes. Each flushed batch
advances atomic progress; extraction resumes after interruptions. No labels enter
feature extraction, and no running statistics are learned on validation/test data.
`preparation_status.json` reports progress and the actual Python PID.

Encoder convolutions use strict IEEE float32 (`strict_fp32: true`), with TF32
disabled during the frozen encoder's forward and the caller's backend settings
restored afterward. The precision policy participates in the cache signature.
This avoids TF32 batch-size-dependent rounding between bulk extraction and
single-image attribution; see [PyTorch numerical accuracy](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html).

## Activation gradients and CAM logging

`CAMVisualizerCallback` is in `src/utils/callback/cam.py`. After each full
validation epoch, it uniformly reservoir-samples up to two examples from each:

- classifier wrong, corrector right;
- classifier right, corrector wrong.

The corrector receives saved **observed artifact labels**, including on held-out
validation images. Clean labels evaluate/select these cases only. Empty groups
log zero counts without inventing examples. Sanity validation and other ranks
do not log images.

Live features must match their cached counterparts within float32 tolerance.
Maps target the actual live predictions. If a numerical class tie changes a
sample's requested disagreement group, it is excluded and recorded under
`skipped_ambiguous` in the manifest and W&B counts. Such a diagnostic sample does
not stop training; a genuinely inconsistent feature cache still raises an error.

Each image has RGB, pre-correction classifier CAM and post-correction **actual
corrector CAM**. The latter differentiates the corrector's chosen class logit
through its feature MLP and the frozen encoder, keeping its observed label fixed.
This differs from merely retargeting the classifier to the corrected class.
Training retains feature detachment; only attribution bypasses it.

The target is `backbone.layer4.1`, the final residual block before global pooling.
The native CAM is 7-by-7. GradCAM creates differentiable input copies and uses
`autograd.grad` without parameter updates or writing parameter gradient buffers.
Freezing parameter updates does not prevent activation derivatives.

W&B keys are `cam/classifier_wrong_corrector_right` and
`cam/classifier_right_corrector_wrong`, plus per-group match/logged counts.
Images, raw 512-channel gradient weights, native/resized CAMs, logits, indices
and labels are also saved under `cam/epoch_NNNN/`. The maps have independent
relative scales. Green boxes enclose normalized CAM values at least 0.6; they
summarize attribution and do not estimate segmentation or calibrated confidence.

This run uploads the requested CAM images and metrics/configuration to the
approved workspace/project. Source code and checkpoints are not uploaded.

## Running and resuming

All Python commands use the repository Conda environment `./venv`. CUDA builds
are installed with that environment's `python -m pip`, from the official
[PyTorch CUDA 12.6 index](https://pytorch.org/get-started/previous-versions/).
The launcher sets the cuBLAS deterministic workspace before initializing CUDA.

On this machine, atomic replacement on `E:` intermittently returns WinError 5.
The active run and feature cache therefore live in
`$env:TEMP/label-noise-consistency/`, with workspace junctions at
`outputs/ebomlc_resnet18_noise70_200epochs_seed42` and
`data/frozen_resnet18_imagenet`. Use the physical local path when restarting.

```powershell
$localRun = Join-Path $env:TEMP 'label-noise-consistency/NEW_RUN'
./scripts/train_resnet18.ps1 -OutputDir $localRun -RunId NEW_WANDB_RUN_ID
```

Resume the same run ID and directory, adding `-ResumeCheckpoint PATH/latest.ckpt`.
Use a fresh run ID/directory for a fresh start. The launcher uses local temporary
cache storage by default (`-CacheDir` overrides it) and executes:

```powershell
conda run --no-capture-output --prefix ./venv python -m src.train experiment=ebomlc_resnet18_wandb hydra.run.dir=OUTPUT_DIR
```

`run_status.json`, `epoch_progress.jsonl`, `wandb_run.json`, `data_manifest.json`
and `latest.ckpt` track training after cache preparation. Testing uses the best
clean-validation checkpoint after all requested epochs.

The active run stopped in validation epoch 76 after 75 complete epochs because
its original TF32 cache and single-image CAMs disagreed near class ties. Its
epoch-75 checkpoint/configuration and TF32 diagnosis are preserved under
`recovery_history/epoch_075_tf32/`. The continuation uses a freshly extracted
strict-float32 cache with the same encoder weights, images, labels and splits.
This numerical precision change begins after epoch 75; the original 75 epochs
used the previous TF32 policy.
