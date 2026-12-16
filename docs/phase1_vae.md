# Two-stage latent label noise

Phase 1 fits a convolutional VAE to **every image in the official CIFAR-10
training split (50,000 images)**. A Lightning callback exports the official
CIFAR-10 test split (10,000 images) and the complete training latent cloud using
the same evaluated weights. Both splits use the original ten CIFAR-10 classes.
Phase 2 generates noisy CIFAR-10 labels from the **training** latent statistics.
Existing bilevel/EBOMLC experiments are independent of this pipeline.

## Dataset categories and splits

The default experiment uses only CIFAR-10: airplane, automobile, bird, cat,
deer, dog, frog, horse, ship, and truck. Training retains all 5,000 images per
class; test analysis retains all 1,000 official test images per class. The two
official splits are kept separate, and the original labels are preserved.

No category mapping is used or required. `include_cifar100` defaults to `false`
in both the Python datamodule and the Hydra configuration, so normal phase-1
runs download and load only CIFAR-10. The optional cross-dataset extension is
disabled for this study.

## VAE objectives

The encoder receives only an image. It produces a diagonal Gaussian
`q(z|x) = N(mu(x), diag(exp(logvar(x))))`. The decoder reconstructs an RGB image
in `[0,1]`; images are not standardized to negative pixel ranges. The latent
dimension and network width are configurable. Group normalization avoids
batch-size-dependent running statistics.

For `model=phase1_infovae`, the objective is

```text
R + warmup * [(1-alpha) KL(q(z|x)||N(0,I))
              + (alpha+lambda-1) MMD²(q(z),N(0,I))]
  + clustering_weight * W/(B+1e-4)
  + classification_weight * CE(classifier(mu), y)
```

`R` is summed squared pixel error averaged over samples, corresponding to a
fixed-variance Gaussian reconstruction term up to an additive constant. KL is
summed over latent coordinates and averaged over samples. MMD uses the biased
(V-statistic), nonnegative IMQ kernel estimator, with kernel constant `2*latent_dim`.
The Gaussian prior comparison uses reparameterized posterior samples, not means.
The coefficients follow the
[InfoVAE objective](https://arxiv.org/html/1706.02262v3).

The clustering term uses equally weighted class groups present in the minibatch:
`W` is mean within-class squared coordinate deviation and `B` is mean squared
deviation of the class centers from their common center. A batch containing
one class contributes zero Fisher loss. The optional auxiliary classifier helps
discourage collapse and labels the learned latent representation. These two
supervised terms are **extensions to InfoVAE**, whose original objective alone
does not require class clusters. Set both weights to zero for an unsupervised
ablation.

For `model=phase1_fvae`, the MMD/InfoVAE regularizer is replaced by `beta * KL`;
the same explicit supervised Fisher criterion and configurable classifier are
used. This is an **FVAE-inspired convolutional adaptation**, motivated by
[Lai et al., FVAE (2022)](https://doi.org/10.1007/s10489-022-03422-6).
The available publisher preview describes Fisher regularization but does not
expose the full objective, so this implementation does not claim an exact
equation-level reproduction of that paper. The extra classifier can be disabled
with `model.classification_weight=0`.

Validation reports reconstruction and periodic Fisher diagnostics. It never
computes a supervised objective on test labels. The best checkpoint is selected
by **training loss**, so neither test label distributions nor test reconstruction
select the checkpoint. Both best and last checkpoints are saved.

## Contrastive and quasi-Gaussian experiments

`model=phase1_contrastive` replaces the Fisher **training** regularizer with
single-view supervised contrastive learning on normalized posterior means.
Same-class peers in the minibatch are positives; all non-self samples form the
denominator. The positive log probabilities are averaged outside the logarithm,
following [Khosla et al. (2020)](https://arxiv.org/abs/2004.11362). Temperature is
`model.contrastive_temperature=0.1`; anchors without a positive peer are skipped.
There is no extra projection head or augmentation branch, so the ablation changes
the clustering loss while retaining the reconstruction and auxiliary-classifier
objectives. Fisher separation is still exported as an evaluation diagnostic.

`model=phase1_quasi_gaussian` adds a finite-variance heavy-tailed candidate. Here
“quasi-Gaussian” explicitly means independent Student-t latent marginals with
`student_df=8` for both posterior and prior. The posterior scale is
`exp(0.5*logvar)*sqrt((df-2)/df)`, so its actual variance remains `exp(logvar)`;
the prior is similarly scaled to unit variance. `df` must exceed two. This is a
defined candidate distribution, not a claim to reproduce a named quasi-Gaussian
VAE algorithm. The encoder location remains the deterministic evaluation latent.

The t posterior uses PyTorch's differentiable
[StudentT.rsample](https://docs.pytorch.org/docs/2.15/distributions.html#studentt).
Its KL regularization uses analytic posterior entropy and a four-sample estimate
of expected prior log density. Finite estimates can be negative and are not
clipped. InfoVAE's MMD draws from the matching t prior. The Gaussian baseline
retains its analytic KL and original sampling path. Both variants export the
same finite-variance moment summaries; the posterior family and degrees of
freedom are recorded in model hyperparameters. The existing stage-2 Gaussian
class likelihood remains a moment-based approximation rather than an exact
Student-t class-mixture density.

```powershell
conda run --no-capture-output --prefix ./venv python -m src.train experiment=phase1 model=phase1_contrastive
conda run --no-capture-output --prefix ./venv python -m src.train experiment=phase1 model=phase1_quasi_gaussian
conda run --no-capture-output --prefix ./venv python -m src.compare_vae --epochs 10
conda run --no-capture-output --prefix ./venv python -m src.utils.viz.comparison --comparison-dir outputs/phase_1_comparison_YYYY-MM-DD_HH-MM-SS
```

The comparison trains all three conditions on full CIFAR-10 with seed 42 and the
same ten-epoch budget. It evaluates final-epoch checkpoints because the warmup
changes the total-loss scale across epochs. Reports contain clean and corrupted
input accuracy, reconstruction MSE, relative latent shifts, and original-latent
cosine silhouette/within-class/between-class similarities. Input corruptions are
fixed Gaussian pixel noise (standard deviation 0.1) and 10% salt/pepper noise;
these measure input robustness, not noisy-label guarantees. The saved CSV/JSON,
training-curve PNG, Markdown report, and selectable 3D gallery expose the results
without assuming the heavier-tailed candidate is better. Each t-SNE is fitted
separately with matching settings; absolute axis positions are not comparable.

## Class distributions and pairwise impurity

The callback saves exact posterior parameters for every image and moment-matched
Gaussian summaries per class. If `m_y = E[mu|y]`, then

```text
S_y = Cov(mu|y) + E[diag(exp(logvar))|y]
S_reg_y = (1-shrinkage)*S_y + (shrinkage*trace(S_y)/D + ridge)*I
D_ij = (m_i-m_j)^T [0.5*(S_reg_i+S_reg_j)]^-1 (m_i-m_j)
impurity_ij = 1/(1+D_ij)
```

`D_ij` is a regularized **Fisher discriminant separation**, not a Fisher-Rao
geodesic distance. Larger values indicate more separated class centers relative
to within-class uncertainty. `impurity` is a heuristic similarity proxy; it is
not an observed labeling error rate or a calibrated overlap probability. Self
similarity is one. Stage 2 excludes self-transitions explicitly.

Cloud-of-means covariance and total posterior covariance are both exported.
Population moments are used. Missing classes have zero-filled moments and an
explicit `present`/`valid_pairs` mask; their matrix entries must not be interpreted
as evidence. Noise generation rejects incomplete statistics. All Fisher
calculations use the original latent coordinates, never t-SNE coordinates.

## Run phase 1

Run from the repository root, using the project's Conda environment:

```powershell
conda run --no-capture-output --prefix ./venv python -m pip install -r requirements.txt

# Full CIFAR-10 fitting and official test analysis:
conda run --no-capture-output --prefix ./venv python -m src.train experiment=phase1

# Fisher VAE adaptation:
conda run --no-capture-output --prefix ./venv python -m src.train experiment=phase1 model=phase1_fvae
```

Defaults are 100 epochs, batch size 128, latent dimension
32, seed 42, one automatically selected accelerator, and ten-epoch diagnostic
cadence. Override `trainer.max_epochs=1` for a one-pass integration check; this
is not a converged research result. Training never subsamples CIFAR-10 unless
the caller explicitly imposes Lightning batch limits.

`train=false ckpt_path=...` on the **training entry point** performs standalone
test/export with the phase-1 callbacks. The generic `src.eval` entry point does
not instantiate analysis callbacks. When evaluating an existing checkpoint,
instantiate the same architecture/objective configuration it used during fitting.

## Artifacts

Each normal run writes to `outputs/phase_1_YYYY-MM-DD_HH-MM-SS/`:

```text
.hydra/                           resolved run configuration/overrides
csv/                              epoch training and evaluation metrics
checkpoints/                      best and last Lightning checkpoints
weights/model.pt                  portable state_dict and model hyperparameters
weights/evaluated.ckpt             exactly the weights used for all exported clouds
manifest.json                     split sizes, completion flags, versions, Git revision
requirements-freeze.txt            exact installed package versions for replay
validation/epoch_NNNN/            periodic CIFAR-10 test distributions and Fisher diagnostics
latents/cifar10_train/
latents/cifar10_test/
    point_cloud.npz               every posterior mean/logvariance and annotation
    point_cloud.csv               the same points in tabular form
    class_distributions.npz       means, both covariance types, counts, pairwise matrices/masks
    statistics.json               definitions, regularization, counts and matrices
    pairwise_fisher.csv
    pairwise_impurity.csv
visualizations/
    cifar10_train_tsne.{html,png,npz,csv,json}
    test_joint_tsne.{html,png,npz,csv,json}
    *_tsne_plotly.json             interactive figure data/layout
```

The test projection embeds the official CIFAR-10 test set in **three dimensions**,
with class and domain annotations. Open the self-contained HTML file in a browser
to rotate, zoom, hover over original sample indices, and toggle classes in the
legend. A static 3D PNG is also saved. The NPZ contains `embedding` and `xyz`
coordinates; `xy` retains the first two coordinates for existing readers.
CSV files contain `x,y,z` plus the original annotations.
Set `callbacks.latent_analysis.tsne_n_components=2` for a two-dimensional export.

The HTML viewer opens with **distribution-free convex hulls** visible, a
**Hull coverage** slider (50-100% in 5% steps, default 100%), and optional
**2nd-degree smoothing** turned off. **Hide class meshes** hides the surfaces;
**Estimate class meshes** shows them again.

At full coverage, each class surface is the exact convex hull of every observed
class point: the smallest convex enclosure, without padding or a fitted shape.
Its vertices are observed samples, and the geometry sidecar records surface
area and volume. At reduced coverage, points are ranked by their Euclidean
distance to the k-th nearest other class point, with
`k=min(N-1,max(3,ceil(sqrt(N))))`. Smaller neighbor radii retain denser regions;
ties preserve input order. The hull is recomputed on that retained fraction.
This makes hulls nested without imposing Gaussian or ellipsoidal contours.
Trimming is a deterministic density rule, not an optimization over all possible
subsets for minimum area. Coverage is a sample fraction, not a probability.

If smoothing is explicitly enabled, a separate regularized quadratic form
provides an ellipsoidal approximation enclosing the retained points. That
optional approximation does not determine the raw hull or point selection.
Five nested surfaces have per-surface opacities `0.2, 0.325, 0.45, 0.575, 0.7`
from the boundary toward the center. Their transparency combines where surfaces
overlap; these layers are visual density cues rather than fitted probability
density levels. All meshes use the displayed 3D t-SNE coordinates. The original
latent-space class statistics remain the basis of the noise-generation stage.
Class legend toggles apply to both the samples and their meshes; camera position
is preserved when coverage or smoothing changes. Flat or undersized classes are
reported instead of being given an invented 3D volume.

To add or update controls in an existing saved viewer without recomputing t-SNE:

```powershell
conda run --no-capture-output --prefix ./venv python -m src.utils.viz.viewer --figure outputs/phase_1_YYYY-MM-DD_HH-MM-SS/visualizations/test_joint_tsne_plotly.json
```

The CLI updates the corresponding HTML, preserves a `.before_meshes.html` backup,
and writes `_meshes.json` with all geometry and estimation settings. Future 3D
callback exports include the controls automatically.

All projection and 3D viewer code is in `src/utils/viz/`: `projection.py` handles
t-SNE/static rendering, `viewer.py` builds the portable HTML, `mesh_controls.js`
implements interaction and local JSON import, and `comparison.py` publishes the
matched-run gallery. `src.utils.latent_viewer` is a compatibility entry point.

The **Plotly graph** textbox selects a saved graph by its name or registered JSON
path; press Enter or click **Load plot**. Suggestions list embedded comparison
graphs. **Choose local JSON** imports another 3D Plotly figure using the browser's
file picker; it also estimates its class meshes locally. A typed arbitrary local
path alone cannot grant browser file access. Add named graphs when building HTML
with `--graph "Contrastive=path/to/other_plotly.json"` (repeatable). The HTML embeds
the catalog, figures, mesh geometry, and Plotly runtime for offline use.

All latent points are saved. By default t-SNE projects up to
10,000 points per visualization using deterministic class/domain stratification;
its NPZ/CSV identifies the precise points plotted. Set
`callbacks.latent_analysis.tsne_max_points=null` to project **all** points.
Projection seed, effective perplexity, iterations, and selection size are saved.
Truncated evaluation batches are marked incomplete in the manifest. A single
device is required; distributed export fails explicitly.

To rerun only test evaluation from an existing phase-1 checkpoint:

```powershell
conda run --no-capture-output --prefix ./venv python -m src.train experiment=phase1 train=false ckpt_path=outputs/phase_1_YYYY-MM-DD_HH-MM-SS/checkpoints/epoch_NNN.ckpt callbacks.latent_analysis.export_train_latents=false
```

This uses the checkpoint weights for the official test set and skips training
latent export and training t-SNE. The default three-dimensional test projection
includes all 10,000 official test images.

## Run phase 2

For contrastive-checkpoint inference followed by empirical mesh inflation,
all-sample soft labels, and weighted label flips, see
[Contrastive VAE mesh-inflation noise](mesh_noise.md). That pipeline uses the
original latent dimensions and has configurable mesh scaling and flip budgets.

```powershell
conda run --no-capture-output --prefix ./venv python -m src.phase2 --phase1-dir outputs/phase_1_YYYY-MM-DD_HH-MM-SS --noise-rate 0.2 --seed 42
```

This writes `outputs/phase_2_YYYY-MM-DD_HH-MM-SS/`. It reads only the saved
**CIFAR-10 training** distributions, uniformly chooses an exact rounded global
flip budget, and samples a different destination class with weights proportional
to Fisher impurity times that point's Gaussian likelihood under each alternative
class. A positive temperature controls destination concentration. Use
`--class-conditional` to omit the point-specific likelihood. The flip selection
is uniform; only the destination is instance-dependent. Class proportions after
corruption are not constrained to remain uniform.

`noisy_labels.npz` retains original point annotations, clean/noisy labels, a true
corruption mask, conditional destination probabilities, and transition counts.
The manifest records requested/realized rates and provenance. Existing phase-2
output directories are never overwritten. This stage creates noisy annotations;
it does not launch another classifier training job.

## Verification

```powershell
conda run --no-capture-output --prefix ./venv python -m pytest tests/test_phase1_vae.py
```

The tests use small synthetic CIFAR-like sources. They cover the CIFAR-10-only
defaults, optimization gradients, deterministic evaluation, split separation, covariance math,
noise budgets, Hydra composition, actual t-SNE, checkpoint round trips, and
complete callback/stage-2 artifact generation. The optional cross-dataset extension
has separate synthetic mapping checks. These tests do not establish scientific
model quality.
