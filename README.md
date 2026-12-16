# Label Noise Consistency (EBOMLC + Cached KDE Membership Noise)

Core research codebase for studying **structured/semantic label noise**, **first-order bilevel meta label correction (EBOMLC)**, **supervised clustering VAEs (Phase 1)**, and **Grad-CAM / Hook-DAG attribution** on CIFAR-10.

---

## Core Project Layout

```text
├── configs/                          # Hydra configurations
│   ├── train.yaml / eval.yaml        # Default entry configs (EBOMLC on CIFAR-10)
│   ├── data/                         # ebomlc_cifar10, ebomlc_resnet18, ebomlc_smoke, phase1_cifar
│   ├── model/                        # ebomlc, ebomlc_resnet18, phase1_{infovae,fvae,contrastive,quasi_gaussian}
│   ├── experiment/                   # ebomlc_mesh, ebomlc_mesh_wandb, ebomlc_resnet18_wandb, ebomlc_smoke, phase1
│   ├── callbacks/                    # ebomlc, phase1, default, model_checkpoint, early_stopping
│   └── logger/                       # csv, wandb, ebomlc_wandb
├── src/
│   ├── train.py                      # Hydra + Lightning training & best-val test entry point
│   ├── eval.py                       # Standalone checkpoint evaluation entry point
│   ├── induce_mesh_noise.py          # Phase-2 inflated-KDE membership cache & label flipping CLI
│   ├── data/
│   │   ├── components/
│   │   │   ├── datasets/cifar10.py   # Raw and transformed CIFAR-10 dataset wrappers
│   │   │   └── label_noise/
│   │   │       ├── classification.py # RandomFlipNoise & GraphStructuredNoise
│   │   │       └── mesh.py           # Inflated KDE, membership entropy/rank, and NPZ membership cache
│   │   └── datamodule/
│   │       ├── cifar10.py            # Standardized CIFAR-10 split (official test kept separate)
│   │       ├── ebomlc.py             # EBOMLCCIFAR10DataModule (cached KDE) & generic EBOMLCDataModule
│   │       ├── frozen_features.py    # Resumable frozen ResNet-18 512D feature cache datamodule
│   │       ├── phase1.py             # Phase-1 VAE CIFAR-10 datamodule
│   │       └── synthetic.py          # Download-free FakeData datamodule for smoke tests
│   ├── models/
│   │   ├── ebomlc_module.py          # Manual-optimization EBOMLC LightningModule
│   │   ├── phase1_module.py          # InfoVAE / FVAE / Contrastive / Student-t VAE LightningModule
│   │   ├── components/
│   │   │   ├── label_correction.py   # LabelCorrectionNetwork MLP & TinyImageClassifier
│   │   │   ├── frozen_resnet.py      # Frozen ImageNet ResNet-18 backbone + trainable linear head
│   │   │   └── cluster_vae.py        # Convolutional VAE + Fisher / SupCon / IMQ-MMD losses
│   │   └── utils/                    # Hook, Hook-DAG, GradCAM, FX visualizer, heatmap overlays
│   ├── optim/
│   │   └── ebomlc.py                 # Native first-order EBOMLC optimizer (arXiv:2605.17833, Alg. 2)
│   └── utils/
│       ├── callback/cam.py           # Classifier vs. actual corrector Grad-CAM validation callback
│       ├── latent_statistics.py      # Moment-matched class statistics & Fisher separation
│       └── loggers/                  # EBOMLCLogger, ArtifactTrainingReport, LatentAnalysisCallback, WandbArtifactHistory
├── data/
│   ├── cifar-10-batches-py/          # Official CIFAR-10 archive
│   └── kde_membership_cache/         # Cached per-sample KDE class-distribution memberships (.npz + .json)
├── outputs/
│   └── phase_2_mesh_contrastive_scale1p5_noise70_seed42/  # Saved 32D VAE mesh-noise artifact
├── docs/                             # Detailed technical notes (ebomlc, mesh_noise, phase1_vae, gradcam, resnet18_cam)
├── document/                         # Research theory log
├── scripts/train_resnet18.ps1        # Local GPU launcher for frozen ResNet-18 EBOMLC runs
└── tests/                            # Unit and integration test suite
```

---

## Environment Setup (Windows)

All Python execution, testing, linting, and type checking must use the repository Conda environment at `./venv`:

```powershell
# Create only if ./venv does not already exist
conda create --prefix ./venv python=3.11 pip -y
conda run --no-capture-output --prefix ./venv python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
conda run --no-capture-output --prefix ./venv python -m pip install -r requirements-dev.txt
conda run --no-capture-output --prefix ./venv python -m pip install --no-build-isolation --no-deps -e .
```

---

## Core Workflows

### 1. KDE Class-Distribution Membership Cache & Label Induction

`src/data/components/label_noise/mesh.py` and `src/induce_mesh_noise.py` compute and cache per-sample KDE class-distribution memberships (`class_log_likelihood`, `soft_labels`, `destination_probabilities`, `membership_entropy`, `entropy_rank`) under `data/kde_membership_cache/`. Once cached, arbitrary flip percentages and selection strategies run instantaneously without re-encoding the VAE:

```powershell
# Flip top 40% highest-entropy samples using the cached KDE memberships
conda run --no-capture-output --prefix ./venv python -m src.induce_mesh_noise `
  --membership-cache data/kde_membership_cache/kde_membership_2327377f3ded758726430149.npz `
  --selection-mode entropy_rank --flip-percent 40 --seed 42

# Or flip 70% uniformly at random from the same cached memberships
conda run --no-capture-output --prefix ./venv python -m src.induce_mesh_noise `
  --membership-cache data/kde_membership_cache/kde_membership_2327377f3ded758726430149.npz `
  --selection-mode random --flip-percent 70 --seed 42
```

### 2. EBOMLC Training (Standardized `EBOMLCCIFAR10DataModule` / `FrozenFeatureCIFAR10DataModule`)

Both datamodules keep the official 10,000-image CIFAR-10 test set completely untouched and split the 50,000 official training images into disjoint class-stratified subsets (`1,000` clean anchors, `5,000` validation, `44,000` noisy training).

```powershell
# Fast offline smoke test (FakeData, 4 batches)
conda run --no-capture-output --prefix ./venv python -m src.train experiment=ebomlc_smoke

# Compact CNN on CIFAR-10 with top 40% entropy-ranked KDE flips
conda run --no-capture-output --prefix ./venv python -m src.train experiment=ebomlc_mesh `
  data.selection_mode=entropy_rank data.noise_rate=null data.flip_percent=40

# Frozen ImageNet ResNet-18 + Grad-CAM validation logging on GPU
conda run --no-capture-output --prefix ./venv python -m src.train experiment=ebomlc_resnet18_wandb `
  data.selection_mode=random data.noise_rate=null data.flip_percent=70
```

### 3. Phase 1 Supervised Clustering VAE

```powershell
conda run --no-capture-output --prefix ./venv python -m src.train experiment=phase1 model=phase1_contrastive
```

---

## Verification

Run tests with a repo-local `--basetemp` on Windows:

```powershell
conda run --no-capture-output --prefix ./venv python -m pytest --basetemp=./venv/.pytest-tmp/run -q
conda run --no-capture-output --prefix ./venv python -m ruff check src tests
conda run --no-capture-output --prefix ./venv python -m mypy --ignore-missing-imports --follow-imports=silent src
```

Detailed module notes are available in [docs/ebomlc.md](docs/ebomlc.md), [docs/mesh_noise.md](docs/mesh_noise.md), [docs/phase1_vae.md](docs/phase1_vae.md), [docs/gradcam.md](docs/gradcam.md), and [docs/resnet18_cam.md](docs/resnet18_cam.md).
