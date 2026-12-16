# 3D pair latents and correction gradients

Open the local [validation dashboard](http://127.0.0.1:8767) and select
**3D latent & gradient**. Pair-table links, pair CAM examples and the sample
inspector also open this view. A directed pair means **true class → observed
noisy class**. Best and worst presets use the saved support-30 validation ranking:
ship → automobile (38/40 repaired) and deer → horse (20/34 repaired).

The atlas contains the saved 5,000 validation images, with 500 samples per true
class. Native CIFAR-10 sample IDs connect every point to the image, predictions,
CAM and exported gradient. Training samples, clean anchors and test images are
excluded from this atlas. Filtering or changing gradient targets preserves the
fitted coordinates. Plotly is bundled locally; no plotting CDN is required.

## Representations and hulls

- **Corrector features · ResNet 512D** uses the exact frozen pooled feature cache
  passed to the final checkpoint's correction module. PCA retains 50 dimensions
  (67.89% of feature variance), followed by a single label-independent 3D t-SNE
  fit. Sampled neighborhood trustworthiness is 0.926.
- **Original VAE · 32D** uses the original posterior means from
  `training_latents.npz`, aligned by native sample ID. This is the representation
  used for noise induction. All 32 PCA dimensions are retained, and sampled
  trustworthiness is 0.863. The trained corrector does not consume these latents,
  so its gradient controls are disabled in this context view.

Both fits use seed 42, perplexity 30 and 750 requested iterations. Trustworthiness
uses a seeded subset of 1,000 points and 10 neighbors, comparing retained PCA
coordinates with the 3D coordinates. These values describe local projection
quality, not corrector accuracy.

Each displayed true-class hull is the exact convex hull of **all 500 projected
validation points of that class**, including samples outside the selected noisy
pair. There is no inflation, trimming, smoothing or density threshold. Hull
triangles are stored explicitly. Class-point context, hull visibility, opacity,
camera rotation and pair fitting can be controlled independently.
The named hull checkboxes independently hide either selected class distribution;
they leave its sample points and correction arrows visible. The master hull
checkbox controls all hulls, including other classes in the optional context.

Arrows are **green for a correct final corrected label** and **red for a wrong
final corrected label**, using held-out ground truth. This outcome color does
not change when choosing a true-class, observed-class or margin gradient target.
For clean diagonal cohorts, these colors mean retained versus damaged labels.

t-SNE positions and hull overlap are visualization geometry. Hull volumes are
not class probabilities, original latent volumes or estimates of the complete
population support; long hull faces can bridge empty areas between samples.

## Native correction gradient and its 3D arrow

Let `h` be the original 512D pooled feature, `y_obs` the fixed observed label and
`z(h, y_obs)` the corrector logits. The exact backpropagated quantity is
`g = ∂s / ∂h`, computed through the correction module with feature detachment
disabled only for this diagnostic. Four score targets are available:

| Target | Score `s` |
|---|---|
| Corrected class | Logit of the corrector's current argmax class |
| True class | Logit of the known true class; diagnostic only |
| Observed class | Logit of the fixed observed label |
| Correction margin | Corrected-class logit minus observed-class logit |

The positive gradient points toward a local increase in that score. The margin
gradient is exactly zero when corrected and observed classes coincide; the UI
does not invent an arrow. The computation uses `autograd.grad` on a cloned
feature input and preserves model modes and parameter gradient buffers. It does
not optimize features, retrain the model or change labels.

The fitted t-SNE has no native out-of-sample transform. To display a direction,
the backend fits an affine map anchored at each stored sample, using up to 96
other nearest neighbors in retained PCA space. Its ridge penalty is 0.001 times
the mean Gram-matrix diagonal. With PCA basis `W` and local map `B`, the displayed
vector is `(W g)ᵀ B`: an **approximate push-forward of the native gradient**,
not a gradient with respect to t-SNE coordinates. It does not differentiate the
t-SNE fitting algorithm.

All pair arrows share one display multiplier. Relative projected magnitudes
are preserved; the arrow-size control changes only this multiplier. The
selected-sample inspector reports the native gradient norm, fraction of gradient
norm retained by PCA, local fit R² and fixed-penalty ridge PRESS
leave-neighbor-out R². Weak or negative predictive fit limits interpretation of
the arrow. Cosines toward the true and observed class centers are computed in
original 512D feature space. They describe first-order alignment, not evidence
that an actual optimization step repairs the label.

## Classifier-boundary view with Oxy as the decision plane

Select **Classifier boundary · Oxy** using its button or the representation
selector. This is a separate, linear 3D projection of the original ResNet
features. The exact epoch-200 classifier weights and biases define the plane;
the fitted t-SNE coordinates are not rotated or used to infer it.

For selected classes `a = true class` and `b = observed class`, let
`d = w_a - w_b`, `c = bias_a - bias_b`, and `n = d / ||d||`.
Their equal-logit hyperplane is `d·h + c = 0`. The boundary normal is the
**difference of the two classifier weight vectors**, including the bias offset
when locating the plane.

The origin is the mean of the two complete true-class validation populations
orthogonally projected onto this hyperplane. X/Y are two orthonormal PCA axes
of those populations after removing their normal components. Z is `n`; hence:

```text
point3D = [u·(h - origin), v·(h - origin), n·(h - origin)]
Z       = (classifier_logit_a - classifier_logit_b) / ||w_a - w_b||
grad3D  = [u·g, v·g, n·g]
```

Oxy (`Z = 0`) is therefore the **exact pairwise equal-logit plane**. Positive
Z favors class `a` over `b`. The view preserves the entire boundary-normal
distance and gradient component; it discards all but two tangent directions.
Tangent variance retained, gradient norm retained, signed distance, pair logit
margin and the margin derivative along `g` are reported. The axes use feature
units with equal geometric scale. Changing the class pair refits its tangent
axes and boundary; changing the gradient target preserves those coordinates.

The classifier has ten classes. Another class may beat both selected classes,
including on Oxy. This pairwise plane does not describe the entire multiclass
decision-region boundary and is not the nonlinear corrector's decision surface.
An equal-class diagonal pair has no such boundary; choose distinct classes.

**Project pair & arrows onto Oxy** replaces the highlighted pair coordinates
`[x,y,z]` with `[x,y,0]` and its arrow `[gx,gy,gz]` with `[gx,gy,0]`. Dashed
guides connect original points with their orthogonal footpoints. The class
clouds and hulls keep their original 3D coordinates. These gradients are
evaluated at the original features: the model is not reevaluated at the
footpoints. The Oxy plane itself can be hidden independently.

**Export boundary projection** downloads all positions, hulls, the native
512D plane normal, offset, 3×512 basis, origin and checkpoint identity. Native
gradient exports in this view also include the boundary vectors and normal
diagnostics. The server caches and saves each pair's arrays as
`latent/boundaries/pair_<a>_<b>.npz`. Its endpoint is
`/api/boundary?true=4&observed=7&target=true&sample=13871`.

## Prepare, run and export

Run from the repository root in the required environment:

```powershell
conda run --no-capture-output --prefix ./venv python -m src.prepare_corrector_latent --analysis-dir outputs/resnet18_corrector_validation_epoch200 --device cuda --iterations 750
./scripts/serve_corrector.ps1 -Port 8767
```

Preparation reuses a matching atlas and rejects a different checkpoint or
projection configuration. Native feature hashes, labels, sample order and saved
validation membership are checked when gradients load. The UI service uses the
local GPU and serializes attribution calls with CAM computation.

Artifacts are under `outputs/resnet18_corrector_validation_epoch200/latent/`:

- `atlas.json`: coordinates, hull triangles, labels, IDs, definitions and quality
  diagnostics for both representations.
- `feature_projection.npz` and `vae_projection.npz`: fixed projection arrays;
  the feature file also records checkpoint identity and the PCA basis.
- `gradients/sample_<native-ID>_<target>.npz`: generated native and PCA
  gradients, approximate 3D vectors, local map, target and checkpoint provenance.

**Export native gradient** downloads a JSON record with the complete 512D
gradient and its interpretation diagnostics. The HTTP endpoints are
`/api/gradient/<native-ID>?target=true` and
`/api/gradient-pair?true=4&observed=7&target=true` (the latter omits the full
native vector from each row). All four target names are `corrected`, `true`,
`observed` and `margin`.

The final epoch-200 checkpoint is pinned by SHA-256
`0bb4f02ba4973851934fa7ea6e0cb875bc62b97a56e1207e14e176b6b3f10ea5`.
Generated visualizations and exports stay local; they are not uploaded to W&B.

## Verification

`tests/test_corrector_latent.py` checks all four gradients against finite
differences, a known linear projection, zero gradients, preservation of model
state, full hull containment, native ID alignment and immutable checkpoints.
`tests/test_classifier_boundary.py` checks orthonormality, bias-aware signed
distances, native-space footpoints, exact gradient projections and the margin
chain rule. The boundary HTTP route and saved projection identity are also
covered by the integration tests.
The opt-in `tests/test_corrector_latent_browser.py` exercises the real local GPU
service, 3D traces, hulls, pair selection, native export, camera continuity,
representation switching, CAM navigation and the mobile layout. Set
`CORRECTOR_VALIDATION_URL=http://127.0.0.1:8767` to run browser QA. Screenshots
and the browser trace are saved in the analysis directory's `qa/` folder.

Projection behavior follows scikit-learn's [t-SNE documentation](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html).
Rendering uses explicit [Plotly mesh triangles](https://plotly.com/python/reference/mesh3d/)
and [cone vectors](https://plotly.com/python/reference/cone/).
