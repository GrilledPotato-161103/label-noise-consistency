# Corrector analysis and local validation UI

The completed frozen-ImageNet ResNet-18 run is analyzed at the **final epoch-200
checkpoint**, with its classifier and corrector evaluated in inference mode.
Training counts use the 44,000 noisy-training samples; primary validation uses
the saved, disjoint 5,000-image validation split. The 1,000 clean anchors are
excluded. The official test result (81.10% classifier accuracy) uses an earlier
classifier-validation-selected checkpoint and is kept separate.

## Findings from the final checkpoint
______________________________
| Validation measure | Result |
|---|---:|
| Original noisy-label accuracy | 29.16% |
| Corrector accuracy | 81.30% |
| Classifier accuracy | 80.78% |
| Corrupted labels repaired | 2,781 / 3,542 (78.51%) |
| Originally clean labels damaged | 174 / 1,458 (11.93%) |
| Clean-label retention | 88.07% |
| Corrector improvement over classifier | +0.52 percentage points |
| Paired 95% interval for that improvement | −0.18 to +1.24 percentage points |
| Exact paired McNemar p-value vs classifier | 0.183 |
| Corrector ECE, 10 confidence bins | 13.23% |

The improvement over noisy annotations is large. The validation advantage over
the classifier is not statistically conclusive. Fixed-checkpoint training
corrector accuracy is 82.15%, versus 81.30% on validation; these are endpoint
inferences rather than moving, training-epoch diagnostic averages.

A directed corruption pair means **true class → observed noisy class**. Pairs
are ranked by the fraction repaired, excluding diagonal clean labels and
requiring at least 30 corrupted validation samples. Of 90 pairs, 33 qualify.

- Best: **ship → automobile**, 38/40 repaired (95.0%; Wilson 95% CI 83.5–98.6%).
  The classifier also achieves 95.0% on this pair.
- Worst: **deer → horse**, 20/34 repaired (58.8%; CI 42.2–73.6%), compared with
  classifier accuracy 73.5%. Ten stay at the wrong horse label; four move to
  another wrong class.

These are descriptive selected extremes with unadjusted intervals. Changing the
minimum support in the UI re-ranks the full table; the saved quantitative CAM
comparison remains the explicitly recorded support-30 comparison.

## Grad-CAM comparison

Each sample offers original RGB, classifier predicted-class CAM, **actual
corrector predicted-class CAM**, and corrector true-class CAM. Corrector maps
differentiate its own class logits through the frozen encoder with the observed
label held fixed. The true-class map is an alternative target, not a correction
the model necessarily chose. Native maps are 7×7 from `backbone.layer4.1`,
resized to the complete 32×32 input. Every panel has its own relative scale.

The sampled ship-pair maps agree more strongly between classifier and corrector:
mean map correlation 0.83 and top-20% overlap IoU 0.57, compared with 0.53 and
0.41 for deer → horse. The representative failed deer example supports horse
in both decision maps; its true-deer contrast has a different, diffuse pattern.
This is compatible with shared visual ambiguity and persistence of the observed
label; it does not identify a causal mechanism by itself.

The diagnostic randomly samples 16 images per selected pair. It replaces the top
20% corrector-CAM pixels with the CIFAR mean and compares the chosen-class logit
drop against eight equally sized random masks per image. The observed label is
unchanged. Mean CAM-minus-random drop is 1.44 for ship → automobile (paired image
bootstrap 95% CI −0.43 to 3.46) and 0.28 for deer → horse (−0.97 to 1.59). Both
intervals include zero, so this small perturbation study does not establish an
advantage over random masking. Masking introduces a distribution shift; there
are no object masks or localization ground truth. Displayed examples are
outcome-selected; quantitative diagnostics use the separate random sample.

## Run and inspect

```powershell
conda run --no-capture-output --prefix ./venv python -m src.analyze_resnet_corrector --run-dir outputs/ebomlc_resnet18_noise70_200epochs_seed42 --output-dir outputs/resnet18_corrector_validation_epoch200 --device cuda --minimum-pair-support 30 --cam-images 16
```

The analysis refuses to overwrite an existing report directory. Its
`report.json` records the checkpoint hash, definitions, pair support, uncertainty,
CAM diagnostics, precision history, unchanged-checkpoint verification and hook
cleanup. NPZ predictions retain full probability precision; interface rows are
rounded for display. CSVs and scientific PNG figures are exported alongside.

```powershell
./scripts/serve_corrector.ps1 -Port 8767
```

Open `http://127.0.0.1:8767`. The server PID and URL are recorded in
`outputs/resnet18_corrector_validation_epoch200/server_status.json`.
For a double-click launcher, use `Open corrector dashboard.cmd` in the project
root. It reuses a healthy server for this checkpoint, or starts it before
opening the browser. The server must be restarted after a reboot or termination.
Opening `index.html` as a local file displays a link to the live dashboard;
browser file-origin restrictions prevent loading its JSON data directly.
It binds to loopback, uses the same `./venv`, and computes uncached CAMs on the
local GPU. Computation is serialized around hooks; weights and original
annotations are never updated. Nothing from this analysis is uploaded to W&B.

- Confusion cells filter the corresponding true/predicted labels. The noisy and
  pair-repair matrices filter true/observed labels instead.
- **Label noise** shows the actual clean-to-noisy confusion matrix for the full
  50,000-sample artifact, the 44,000 noisy-training samples, or 5,000 validation
  samples. Counts are computed from label differences after verifying the
  artifact hash and native split IDs. Impurity is the off-diagonal fraction:
  70.00%, 69.98%, and 70.84%, respectively. Choose counts, true-class row
  percentages, or observed-class column percentages; inspect individual cells,
  export CSV/JSON, and drill down to validation samples. Diagonal unchanged
  labels are green and off-diagonal flips are red. The full artifact includes
  the 1,000 anchor samples before their labels are replaced with clean targets.
- Samples can be filtered by classes, corruption/correction outcome, high
  confidence errors, and native sample ID.
- The inspector offers independent opacity/ROI controls, live score bars and
  classifier/corrector/true-class CAMs. A flat positive-evidence map has no ROI.
- The [3D latent and correction-gradient view](corrector_latent.md) locates
  noisy pairs inside the true-class convex hulls, connects points to CAMs, and
  exports exact native feature gradients with approximate 3D arrow diagnostics.
- Accept/reject/uncertain reviews, proposed labels and notes are stored in the
  browser under the exact checkpoint hash. Export JSON to preserve or transfer
  them. They do not change training labels or silently retrain the model.

Browser QA exercises the actual GPU service, matrix drill-down, pagination, CAM
controls, local review persistence/export, and desktop/mobile layouts. Its
disposable-context review is explicitly marked as automated QA, not a human
annotation. Evidence is under the report's `qa/` directory.
