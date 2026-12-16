# Contrastive VAE mesh-inflation noise

`src.induce_mesh_noise` loads the saved **contrastive Gaussian CIFAR-10 VAE**,
encodes every official training image with frozen weights, inflates each class
distribution in the original **32-dimensional posterior-mean space**, preassigns
soft labels to every point, then flips exactly the requested fraction of labels.
The official test split and t-SNE coordinates are not used.

## Geometry and likelihood

For class `c`, let `m_c` be its empirical latent mean and `z_i` its training points.
The inflated support points are

```text
v_i = m_c + s * (z_i - m_c)
```

This scales the entire convex hull by `s` about `m_c`. All support points are
saved, giving an exact implicit representation of that hull. The implementation
does not enumerate the potentially enormous number of facets in 32 dimensions.
`s=1.5` means 1.5 times each linear extent; covariance scales by 2.25.
The query points themselves remain at their original latent coordinates.

A mesh boundary alone does not define label likelihoods. Here each class uses
an equal-component **Gaussian kernel density estimate (KDE)** on its inflated
empirical cloud, rather than replacing the cloud with one Gaussian or assuming
uniform density inside its hull. Gaussian kernels also give nonzero density
outside the hull. There is no hard hull-membership gate.

With population covariance `S_c` of the original posterior means, defaults are

```text
S_reg_c = 0.95*S_c + (0.05*trace(S_c)/D + 1e-4)*I
h_c = bandwidth_factor * n_c**(-1/(D+4))
H_c = (s*h_c)**2 * S_reg_c
p_s(z|c) = mean_i Normal(z; v_i, H_c)
soft[c] = softmax_c(log(p_s(z|c)) / temperature)
```

This is exact homothetic inflation of a KDE: both its component centers and
bandwidths scale, so `p_s(z|c) = p_1(m_c+(z-m_c)/s|c)/s**D`. The encoder's
posterior variances are saved but do not enter the KDE of posterior means.
Class priors are uniform. All likelihoods are evaluated in chunks and normalized
in log space. The KDE includes every training point, including its own class
component; this is an in-sample noise construction, not a held-out density score.

## Flipping and membership cache

Soft labels (class-distribution membership functions `q_i(c)`), conditional
off-class destination weights, Shannon entropy `membership_entropy`, normalized
entropy `membership_entropy_normalized`, and descending `entropy_rank` (rank `0`
= highest entropy, with log-space off-class log-odds tie-breaking) are computed
for **all** samples before selection and cached in `data/kde_membership_cache/`
(configurable via `--membership-cache-dir` or reused directly via
`--membership-cache`).

Two selection modes are supported via `--selection-mode` (with exact flip budget
`floor(rate * N + 0.5)` set by `--noise-rate` in `[0, 1]` or `--flip-percent` in
`[0, 100]`):

- `random` (default): uniformly samples `floor(rate * N + 0.5)` indices without
  replacement.
- `entropy_rank`: selects the top `floor(rate * N + 0.5)` samples with the
  highest membership entropy (`entropy_rank < budget`).

For each selected sample with original class `y`, the replacement is drawn from
the preassigned soft labels conditioned on `c != y`. These conditional weights
are normalized directly from log likelihoods, avoiding underflow when the clean
class has almost all soft mass. Unselected hard labels stay unchanged; their soft
labels and entropy ranks are still saved.

At **1.5x scale and 70% flips**, all 50,000 training points receive ten soft-label
weights and exactly **35,000 labels change**. Class proportions after corruption
are not constrained. Scaling changes overlap and destination weights independently
of the user-controlled total number of flips. These probabilities are a defined
noise-induction model, not calibrated real-world annotation-error probabilities.

## Run

From the repository root, with the required `./venv` Conda environment:

```powershell
# Compute + cache KDE memberships and flip 70% uniformly:
conda run --no-capture-output --prefix ./venv python -m src.induce_mesh_noise --checkpoint outputs/phase_1_comparison_2026-11-03_17-04-34/contrastive_gaussian/checkpoints/epoch_009.ckpt --mesh-scale 1.5 --flip-percent 70 --selection-mode random --seed 42

# Reuse the cached memberships instantly to flip top 40% highest-entropy samples:
conda run --no-capture-output --prefix ./venv python -m src.induce_mesh_noise --membership-cache outputs/phase_2_mesh_contrastive_scale1p5_noise70_seed42/noisy_labels.npz --flip-percent 40 --selection-mode entropy_rank --seed 42
```

The default device is CUDA if available, otherwise CPU. Use `--device cpu` to
force CPU inference. Data must already be present under `data/` (or `--data-dir`);
this command does not train the VAE or download CIFAR-10. The checkpoint must
declare contrastive clustering. Existing output directories are never overwritten.

Each `outputs/phase_2_mesh_YYYY-MM-DD_HH-MM-SS/` contains:

- `training_latents.npz`: all native sample indices, means, log variances, and labels.
- `inflated_distributions.npz`: inflated support in native sample order, centers,
  class counts, and KDE kernel covariances; enough to reconstruct the density.
- `noisy_labels.npz`: original annotations, clean/noisy labels, full soft labels,
  class log likelihoods, conditional destination probabilities, selected indices,
  corruption mask, and transition counts. Class columns use CIFAR-10 native order.
- `labels.csv`: one row per sample with clean/noisy labels and both sets of weights.
- `manifest.json`: checkpoint SHA256, hyperparameters, split, density definitions,
  settings, realized flip budget, entropy, and transition counts. `complete` is
  false until all outputs are written successfully.
- `requirements-freeze.txt`: installed package versions.

The earlier Fisher-impurity method in `src.phase2` remains available independently.

```powershell
conda run --no-capture-output --prefix ./venv python -m pytest tests/test_mesh_noise.py
```
