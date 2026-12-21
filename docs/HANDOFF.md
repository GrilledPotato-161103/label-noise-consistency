# Research & Engineering Handoff: Intrinsic Concept Representations & EBOMLC Label-Noise Tolerance

Use this file to resume work seamlessly on another machine (e.g., a Linux GPU server) by `@mention`-ing `docs/HANDOFF.md` in a new Antigravity chat.

---

## 1. Core Hypothesis & Harmonized Scientific Design

**Research Question:** How does the quality and structure of concept representations in an encoder's intrinsic space affect a downstream classifier (`net`, $w$) and label-correction decoder (`meta_net`, $a$) under label noise in EBOMLC?

A 4-specialist design review (Representation Theorist, Label-Noise Scientist, Experimental Methodologist, Systems Architect) converged on the following locked principles:

1. **Zero-Edit EBOMLC Guarantee (0-Line Diff):**
   Core EBOMLC files stay completely untouched:
   - `src/models/ebomlc_module.py`
   - `src/optim/ebomlc.py`
   - `src/models/components/label_correction.py`
   - `src/models/components/frozen_resnet.py`
   All checkpoint loading, feature normalization, causal subspace projections, and concept decomposition happen strictly outside EBOMLC via `CheckpointFrozenResNet18Classifier` + standalone scripts.

2. **Strict Separation of Observables (Frozen Backbone):**
   - **Static Intrinsic Geometry $\mathcal{S}_{\text{enc}}(\phi_n)$:** Varies only across backbone checkpoints $\phi_n$ (invariant during EBOMLC). Measured via effective rank $r_{\text{eff}}$, ridge-stabilized Neural Collapse $\mathcal{NC}_1$, adaptive-rank ReLU-orthant NMF ($K^* = \operatorname{clip}(\lceil 1.5\, r_{\text{eff}} \rceil, 10, 64)$), Hoyer sparsity, reconstruction $R^2$, and Concept Completeness $\eta_{\text{comp}}$.
   - **Downstream Concept Utilization $\mathcal{S}_{\text{use}}(\phi_n, w_\tau, a_\tau)$:** Evolves across EBOMLC epochs and noise rates. Evaluated **separately** for `w` (chance-adjusted retention $R$, net recovery $\Gamma_{\text{EBOMLC}}$, causal concept-importance Spearman alignment, off-concept spectral leakage $\rho_\perp$) and `a` (corrupted-sample recovery recall, clean preservation, noise-detection AUROC, copy-rate, $y_{\text{obs}}$ shortcut dependence $\text{Dep}_y$, Tanh saturation, and Decoder Concept Contradiction Alignment `DCCA` via native `meta_net.logits(..., detach_features=False)`).

3. **Dyadic $1/2^n$ Performance-Step Checkpoint Stride (Zero Downstream Peeking):**
   Backbone checkpoints are saved at `step=0`, densely every 15–25 optimizer steps during epochs 1–5 (where 10-class accuracy jumps rapidly past 50%), and every epoch thereafter. Checkpoints are selected post-hoc strictly on held-out **backbone validation accuracy**:
   $$A_{\text{target}}(n) = A_{\max} - \frac{A_{\max} - A_0}{2^n}, \qquad n \in \{0, 0.5, 1, 2, 3, 4, 5, \infty\}$$
   Logarithmic density near $A_{\max}$ directly resolves late-stage concept sharpening and 9-dimensional Neural Collapse ($\mathcal{NC}_1$ on 10-class pretraining).

4. **Canonical Feature Normalization (Train-Split Global Per-Coordinate RMS = 1):**
   Raw `strict_fp32=True` (`allow_tf32=False`) post-ReLU 512-dim features are scaled by a single positive scalar computed strictly on the downstream training split:
   $$\tilde{Z}_n = \frac{Z_n}{s_n}, \qquad s_n = \sqrt{\frac{1}{N_{\text{train}} D} \|Z_{n,\text{train}}\|_F^2}$$
   This preserves $\tilde{Z}_n \ge 0$ (ReLU positive orthant), NMF cones, $\mathcal{NC}_1$, $r_{\text{eff}}$, and relative sample norms while balancing feature coordinates against `LabelCorrectionNetwork`'s default `nn.Embedding(num_classes, 128)` ($\mathcal{N}(0, 1)$) initialization and preventing `Tanh` saturation.

5. **Pre-Registered Causal Falsification Hierarchy (Disaggregated `w` vs. `a`):**
   - Observational curves across checkpoints alone cannot separate concept geometry from rising clean linear separability ($A_{\text{oracle}}$).
   - **Decisive Test (Phase 2 — still to run):** Memmap-only causal ablations via `CheckpointFrozenResNet18Classifier(projection_path=...)` with **post-projection RMS = 1 re-scaling**:
     - **Intervention A:** Clean-accuracy-matched ($\pm 0.5\%$ on val) concept subspace $P_C$ vs. $P_{\text{PCA}}$ vs. Random $P_R$ vs. Residual $P_{D\setminus C}$.
     - **Intervention B:** Top-20% vs. Random-20% vs. Bottom-20% causal-importance concept ablation.
     - **Intervention C:** Haar-random orthogonal rotation $Q \tilde{Z}_n$ ($Q \in O(512)$), keeping linear SGD (`w`) invariant while testing axis-aligned monosemanticity in Adam/`Tanh` (`meta_net`).
   - If clean-accuracy-matched Interventions A & B show no statistically significant advantage (95% bootstrap CI + Holm–Bonferroni across $\ge 3$ seeds), $H_1$ is falsified for that component (`w` or `a`).

---

## 2. Active Pipelines & Current Disk Status

### Primary Active Track: CIFAR-10 ResNet-18 Backbone $\to$ CIFAR-100 EBOMLC
- **Backbone:** Native `32×32` CIFAR-stem ResNet-18 (`3×3` stride-1 `conv1`, `Identity` maxpool $\to$ `4×4` spatial `layer4.1`, 512-dim pooled output).
- **Downstream EBOMLC:** Official CIFAR-100 (100 fine classes, 50k train split into disjoint stratified 2% clean anchors = 10/class, 10% val = 50/class, 88% noisy train = 440/class; untouched 10k test). Supports `noise_type=symmetric` and `noise_type=superclass` (flips strictly within the 20 official CIFAR-100 coarse superclasses).
- **Status as of handoff (Windows RTX 4060 machine):**
  - **Completed:** Stage 0 CIFAR-10 ResNet-18 (`seed=42`, 100 epochs) finished in `outputs/cifar10_resnet18_seed42/` with **95.90% val / 94.67% official test accuracy** (`candidate_checkpoints.jsonl` + `candidates/` on disk).
  - **Not yet run on Linux:** Stage 1 (`select_stride_checkpoints.py --rms-dataset cifar100`), Stage 2 (CIFAR-100 EBOMLC sweep across all $1/2^n$ checkpoints with W&B), Stage 3 (`evaluate_stride_transfer.py` concept decomposition + baselines + W&B summary), and Phase 2 causal projection scripts (`build_causal_projections.py`).
  - *(Note: If you move to a fresh Linux server without copying `outputs/cifar10_resnet18_seed42/`, `launch_cifar10_to_cifar100.sh` automatically runs Stage 0 first and skips it if already present.)*

### Secondary Ready Track: Original ImageNet-10 $\to$ CIFAR-10
- Uses canonical Original ImageNet-10 (Chang et al., ICCV 2017 — 10 synsets: `n02056570`, `n02085936`, `n02128757`, `n02690373`, `n02692877`, `n03095699`, `n04254680`, `n04285008`, `n04467665`, `n07747607`) with built-in CIFAR-10 stratification (**7 overlapping** vs. **3 non-overlapping** control classes: `deer, frog, horse`).
- Code & configs are implemented and tested (`src/data/components/imagenet10.py`, `scripts/train_imagenet10_backbone.py`, `configs/experiment/ebomlc_imagenet10_stride.yaml`), awaiting an ImageNet-10 dataset directory if you run that track later.

---

## 3. Repository File Map (All New / Updated Files)

| File | Purpose |
| :--- | :--- |
| `src/models/components/checkpoint_frozen_resnet.py` | `CheckpointFrozenResNet18Classifier(FrozenResNet18Classifier)` supporting `stem="cifar"\|"imagenet"`, `checkpoint_path` (strict full-key check), `feature_scale` (`global_rms`), `projection_path` + `post_projection_scale`, cached-2D passthrough, and SHA-256 `feature_signature()`. |
| `src/data/datamodule/ebomlc_cifar100.py` | `EBOMLCCIFAR100DataModule` & `FrozenFeatureCIFAR100DataModule` (100 classes, `symmetric` & `superclass` noise, SHA-256 memmap caching, duck-typed to `FrozenFeatureCacheCallback`). |
| `src/data/components/imagenet10.py` | Original ImageNet-10 canonical 10-synset metadata & flexible folder/ILSVRC loader. |
| `src/models/utils/scoped_breakpoint.py` | Memory-safe `ScopedBreakpointSession` context manager over `BreakpointController` (cleans `Breakpoint.list_of_breakpoints`). |
| `src/utils/loggers/artifact_training.py` | Generalized confusion matrix & clean-test reporting from hardcoded 10 classes to `dm.num_classes` (supports 100-class CIFAR-100). |
| `scripts/train_cifar10_backbone.py` | Trains native `32×32` CIFAR-stem (or `224×224` ImageNet-stem) ResNet-18 on CIFAR-10 with dense-early + per-epoch snapshots. |
| `scripts/train_imagenet10_backbone.py` | Trains ResNet-18 on Original ImageNet-10 with dense-early + per-epoch snapshots. |
| `scripts/select_stride_checkpoints.py` | Post-hoc dyadic $1/2^n$ selection strictly on backbone val + optional `--rms-dataset cifar100\|cifar10` scale computation $\to$ `CheckpointManifest.json`. |
| `scripts/run_cifar10_to_cifar100_pipeline.py` | Resumable orchestrator (Stage 0 auto-backbone $\to$ Stage 1 stride selection $\to$ Stage 2 EBOMLC sweep $\to$ Stage 3 evaluation, with `--wandb`). |
| `scripts/evaluate_stride_transfer.py` | Computes `r_eff`, `NC1`, adaptive-rank NMF (`R^2`, sparsity, completeness), matched baselines (`Oracle-Linear`, `Anchor-Linear`, `Noisy-ERM`), post-hoc `w` & `a` metrics, and W&B summary table. |
| `scripts/inspect_stride_pipeline.py` | Live terminal inspector (`--watch`, `--tail`) reading `pipeline_status.json`, `CheckpointManifest.json`, per-run `run_status.json`/`test_results.json`, and `stride_transfer_analysis.json`. |
| `scripts/launch_cifar10_to_cifar100.sh` | Turnkey Linux bash launcher (LF-only, `nohup` detached or `--foreground`, W&B on by default). |
| `scripts/launch_cifar10_to_cifar100.ps1` | Windows PowerShell detached launcher. |
| `configs/data/ebomlc_cifar100_resnet18.yaml` | Hydra datamodule config for `FrozenFeatureCIFAR100DataModule`. |
| `configs/model/ebomlc_cifar10_to_cifar100.yaml` | Hydra model config (`num_classes: 100`, `stem: cifar`, `input_dataset: cifar100`, `backbone_dataset: cifar10`). |
| `configs/experiment/ebomlc_cifar10_to_cifar100.yaml` | Local CSV experiment config for CIFAR-10 $\to$ CIFAR-100 EBOMLC. |
| `configs/experiment/ebomlc_cifar10_to_cifar100_wandb.yaml` | W&B-enabled experiment config (`WandbArtifactHistory`, safe `${oc.env:WANDB_RUN_ID,null}`). |
| `configs/model/ebomlc_imagenet10_ckpt.yaml` & `configs/experiment/ebomlc_imagenet10_stride.yaml` | Hydra configs for the Original ImageNet-10 $\to$ CIFAR-10 track. |
| `tests/test_imagenet10_stride.py` | 5 unit & parity tests (all passing; verifies 32-image cached-vs-live FP32 parity `< 1e-6`, `4×4` CIFAR stem, 100-class untouched EBOMLC step, and zero-leak hooks). |

---

## 4. Environment & Run Commands (Linux)

Per `AGENTS.md`, always use the Conda environment at `./venv`:

```bash
# 1. Verify tests & environment
conda run --no-capture-output --prefix ./venv python -m pytest tests/test_imagenet10_stride.py -q
conda run --no-capture-output --prefix ./venv wandb login

# 2. Launch full resumable pipeline on Linux (Stages 0 -> 1 -> 2 -> 3, W&B enabled)
chmod +x scripts/launch_cifar10_to_cifar100.sh
./scripts/launch_cifar10_to_cifar100.sh --gpu 0 --noise-type symmetric --flip-percent 40 --seed 42

# (Optional) Superclass semantic noise arm:
./scripts/launch_cifar10_to_cifar100.sh --gpu 0 --noise-type superclass --flip-percent 40 --seed 42 \
  --wandb-group c10-to-c100-superclass40-seed42

# 3. Inspect progress anytime
conda run --no-capture-output --prefix ./venv python scripts/inspect_stride_pipeline.py --watch 15 --tail 10
```

---

## 5. Immediate Next Steps After First Sweep Completes
1. **Inspect `stride_transfer_analysis.json` / W&B `stride/concept_and_noise_table`** to check whether CIFAR-100 transfer & noise tolerance peak mid-stride (before CIFAR-10 9D Neural Collapse) or monotonically increase to `n_inf`.
2. **Run multi-seed & second noise arm:** Repeat with `seed ∈ {42, 43, 44}` and `noise_type=superclass` (plus `flip_percent ∈ {20, 40, 60}` and `Anchor-MLP` capacity control).
3. **Implement Phase 2 Causal Projections (`scripts/build_causal_projections.py`):** Generate val-calibrated `512×512` matrices for Interventions A ($P_C, P_{\text{PCA}}, P_R, P_{D\setminus C}$), B (top/bottom-20% concept drop), and C (Haar-random rotation $Q$) with post-projection RMS = 1 scaling, and pass them via `model.net.projection_path=...` and `model.net.post_projection_scale=...` into untouched `src/train.py`.
