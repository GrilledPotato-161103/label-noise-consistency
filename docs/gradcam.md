# Hook plugins and Grad-CAM decision visualization

The user-provided hook infrastructure is installed in `src/models/utils/`:
`hook.py`, `hook_dag.py`, `var.py`, and `fx_visualizer.py`. Its source is
[vhsc_multimodal_vhsc/src/plugins](https://github.com/GrilledPotato-161103/vhsc_multimodal_vhsc/tree/d16f6928caa42d83705f3d630fa8f1fefcd8fa47/src/plugins),
pinned at commit `d16f6928caa42d83705f3d630fa8f1fefcd8fa47`.
`UPSTREAM.json` records upstream hashes and local adaptations. The integration
uses relative imports, removes import-time root-path mutation, gives each
breakpoint an independent kwargs dictionary, fixes breakpoint metadata lookup,
and preserves kwargs/valid flags in snapshots. Unrelated uncertainty heads and
reconstructors from that repository are outside this visualization integration.

## GradCAM as an nn.Module

```python
from src.models.utils import GradCAM, cam_bounding_boxes, overlay_heatmaps

# model is the existing EBOMLCLitModule; explain its CNN, which returns logits.
explainer = GradCAM(model.net, target_layer="net.2")
maps = explainer(normalized_images)  # (N, 1, H, W), predicted class per sample
details = explainer.explain(normalized_images, target_classes=clean_labels)
overlays = overlay_heatmaps(raw_rgb_images, details.heatmaps, alpha=0.5)
boxes = cam_bounding_boxes(details.heatmaps, threshold=0.6)
```

The target can also be a module object. If omitted, the last named `Conv2d` is
selected; specify the exact layer when the architecture contains other branches.
`target_classes` accepts an integer for the whole batch, an integer tensor `(N,)`,
or `None` for each image's predicted class. Shared modules called multiple times
require an explicit `target_call_index` (negative indices are supported).

`GradCAM` uses the installed **BreakpointController**, with a non-mutating
after-hook to capture the target feature tensor. It differentiates selected
**class logits**, spatially averages their activation gradients, weights/sums
the feature maps and applies ReLU, following
[Selvaraju et al., ICCV 2017](https://arxiv.org/abs/1610.02391).
Maps are bilinearly resized and independently min/max normalized. A constant map
has no spatial contrast and returns zeros. `GradCAMResult` exposes detached
`heatmaps`, `native_heatmaps`, `logits`, `target_classes`, and `layer_name`.

Hooks and captured graphs are cleared after every call, including exceptions.
The implementation works with frozen parameters and inside `no_grad` or
`inference_mode` by making a fresh differentiable input clone. It uses
`autograd.grad`, so parameter `.grad` buffers and requires-grad flags are
preserved. All per-module training flags are restored after temporary evaluation;
standard batched explanations assume independent evaluation-mode samples.

The wrapper does not preprocess inputs. Pass the same normalization used for
training. `overlay_heatmaps` instead expects original RGB display tensors in
`[0,1]`. ROI boxes use `(x0,y0,x1,y1)` with exclusive upper bounds, enclose all
pixels above a relative CAM threshold, and return `None` when no pixel qualifies.
They are attribution summaries, not calibrated masks or validated object ROIs.
Positive-evidence Grad-CAM does not display negative class evidence.

## Applied EBOMLC gallery

```powershell
conda run --no-capture-output --prefix ./venv python -m src.visualize_predictions --run-dir outputs/ebomlc_mesh_noise70_50epochs_seed42_resumed --output-dir outputs/ebomlc_gradcam_epoch200 --candidates 512 --per-outcome 3 --threshold 0.6 --seed 42
```

The command defaults to the final `latest.ckpt`. Supply `--checkpoint` for another
checkpoint and `--target-layer` for a different feature layer. It samples a
seeded class-balanced candidate pool from the saved **noisy-training indices**,
excluding clean anchors, validation and test samples. It then chooses contrasting
repaired/unrepaired/retained-clean/damaged-clean cases, preferring different true
classes. Selection is illustrative, not an unbiased accuracy/prevalence estimate.

Each case shows original RGB, predicted-class and clean-class Grad-CAM/ROI
overlays, and both classifier and corrector probabilities. The maps explain only
the CNN; the label corrector is a detached-input MLP with no spatial convolutional
feature layer. Outcome categories describe the corrector, so a repaired label can
coexist with a wrong CNN prediction. Nothing is uploaded to W&B by this command.

Outputs:

- `gallery.html` and `overview.png`: offline prediction/ROI gallery.
- `cases/*.png`: individual class-contrast and probability figures.
- `predictions.csv`: labels, scores, outcomes and ROI coordinates.
- `gradcam_arrays.npz`: normalized/native CAMs, logits, corrector probabilities,
  sample indices, and ROI boxes in native 32×32 coordinates.
- `model_graph.txt`: the installed FX viewer's module-depth graph.
- `manifest.json`: checkpoint/source hashes, target layer, ROI threshold, seed,
  provenance and checks that weights stayed unchanged and hooks were removed.

```powershell
conda run --no-capture-output --prefix ./venv python -m pytest tests/test_gradcam.py
```

Tests include analytically known class-specific regions, frozen/inference-mode
execution, state/gradient preservation, shared-layer ambiguity, failure cleanup,
nonfinite-gradient rejection, hook/DAG data flow, and real gallery generation on
small synthetic CIFAR-like data.
