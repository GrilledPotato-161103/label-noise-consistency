---
title: Noisy Label Learning theory
aliases:
  - Noisy label learning research log
  - Structured noise and meta label correction
updated: 2026-12-02
status: active-research
tags:
  - research/noisy-label-learning
  - structured-noise
  - bilevel-optimization
  - representation-learning
  - label-correction
---

# Noisy Label Learning theory

> [!abstract] Research direction
> Study how the **structure of annotation noise**, the **geometry of a representation**, and the **learning dynamics of a label corrector** interact. We have implemented reproducible corruption generators, clustering VAEs, a first-order bilevel optimizer, correction diagnostics, and interactive geometry/gradient tools. The outstanding scientific question is whether these mechanisms improve recovery beyond strong representation and classifier baselines under controlled, realistic noise.

This note consolidates the discussion, repository implementation, and saved experimental reports available on **2026-12-02**. It distinguishes implemented behavior, measured results, and untested proposals. Repository root: `E:/IAI/Lab/Research/label-noise-consistency`.

Related vault notes:

- [[Meta-Label Correction]] — differentiable lookahead and meta-gradient reading, including the November 29 diagrams.
- [[bilevel/Bi-level (for noisy samples)]] — initial classifier/corrector formulation.
- [[bilevel/input_dependent-structured_noise]] — conditioned locality, distribution dilution, overlap, and encoder proposals.
- [[bilevel/structured-label-noise-survey-obsidian]] and [[bilevel/noisy-labels-in-the-wild-survey]] — broader taxonomy and research survey.

## 1. Problem and notation

Let $X$ be an input, $Y$ its clean label, and $\widetilde Y$ the observed annotation. The corruption channel is

$$
T_{ij}(x)=P(\widetilde Y=j\mid Y=i,X=x).
$$

The project separates three problems:

1. **Generate controlled noisy supervision:** start with known clean labels and construct a recorded corruption channel.
2. **Learn with weak labels:** use a large noisy set $D_{\mathrm{weak}}$ and a much smaller trusted set $D_{\mathrm{clean}}$.
3. **Explain correction:** identify which labels are repaired or damaged, where this happens in feature space, and which evidence influences each network.

The simulator knows clean labels. The learner may use trusted anchors, but clean targets attached to noisy examples must remain diagnostic-only. Synthetic ground truth is not a resource available in an arbitrary real noisy dataset.

```mermaid
flowchart TD
    A["Official CIFAR-10 training: 50,000 clean originals"] --> B["Supervised clustering VAE: 32D"]
    B --> C["Training latent statistics / inflated KDE"]
    C --> D["Saved noisy annotations and soft-label diagnostics"]
    D --> E["44,000 noisy train / 1,000 trusted anchors / 5,000 validation"]
    E --> F["EBOMLC classifier + observed-label corrector"]
    F --> G["Frozen-checkpoint repair, CAM, latent and gradient analysis"]
    F --> H["Validation-selected classifier test evaluation"]
    T["Official clean test: 10,000 images"] --> H
```

### Noise mechanisms considered

| Mechanism | Meaning | Project status |
|---|---|---|
| Uniform random flips | Selected labels change uniformly to another class | Implemented baseline |
| Class-conditional/asymmetric noise | A fixed transition matrix depends on the clean class | Implemented, including a graph-walk generator |
| Instance-dependent noise | Destination and/or corruption probability depends on input/latent position | Implemented latent-dependent destinations; overlap-dependent selection remains a proposal |
| Hierarchical, annotator, spatial, temporal, adversarial, open-set, multi-label noise | Additional structure changes the channel or label space | Surveyed; not established experiments in this implementation |

**Working premise:** equal global noise rates need not imply equal difficulty. Geometry, transition concentration, ambiguous subgroups, and representation quality can matter. This is the research motivation, not a conclusion proved by the current experiments.

The survey also raises an identifiability issue: jointly recovering an unrestricted clean posterior and unrestricted $T(x)$ from one noisy annotation per input requires additional assumptions or information. Trusted labels, repeated annotations, restricted transitions, and representation assumptions are possible sources of information; none should be hidden in a claim of general label recovery.

## 2. Structured noise on a class graph

`GraphStructuredNoise` represents classes as vertices of a directed weighted graph. Its one-step row-stochastic matrix $P$ has clean/source classes on rows and destination classes on columns.

With selection probability $q$ and $k$ propagation steps,

$$
T=(1-q)I+qP^k,
\qquad
P(\widetilde Y\ne i\mid Y=i)=q\left[1-(P^k)_{ii}\right].
$$

Implemented controls include random or ring topology, off-diagonal edge density, outgoing-weight uniformity, connectivity, self-loops, independent graph/sampling seeds, and explicit transition-matrix loading from JSON/CSV/NPY. Generated connected graphs use a spanning directed cycle plus additional edges. Random outgoing weights are blended with uniform weights; the uniformity parameter is not a Dirichlet concentration.

Important distinctions resolved during implementation:

- Selection rate is not necessarily the realized changed-label rate. Cycles and self-loops can return a selected label to its original class; more propagation steps need not produce more final errors.
- Default minimum off-diagonal density is $1/(C-1)$, since every generated row has an outgoing edge. Arbitrarily lower densities are rejected.
- A graph **on classes** remains class-conditional unless the transitions also depend on $x$. It does not by itself create spatially correlated errors among images.
- The dataset wrapper samples corruption once and caches it across epochs/workers.
- Save the **one-step** matrix $P$, not the already effective $T$, when reconstructing this generator. Preserve class order, seeds, propagation count, and sample order.

Sources: `docs/label_noise.md`; `src/data/components/label_noise/classification.py`; `tests/test_graph_structured_noise.py`.

## 3. Representation hypothesis: preserve locality without destroying overlap

The earlier proposal was to build a representation that supports meaningful within-class neighborhoods and comparable class distributions. Cross-entropy alone does not explicitly specify the required metric geometry; maximizing compactness can also remove the variation needed to model ambiguous regions.

Ideas discussed in [[bilevel/input_dependent-structured_noise]] include:

- Conditional locality: same class and relevant condition should imply useful local similarity, while pose, subtype, domain, and residual variation remain represented.
- Separate semantic, condition/context, and residual subspaces: $z=[z_{\mathrm{sem}},z_{\mathrm{cond}},z_{\mathrm{res}}]$.
- Metric/triplet/SupCon losses combined with neighborhood preservation, variance floors, reconstruction, or an initially frozen self-supervised backbone.
- Candidate encoders: ResNet/ViT, conditional VAE, normalizing flow, disentangled and graph/patch encoders. Only a subset has been implemented here.
- Complementary diagnostics: Fisher separation, MMD, transport distances, neighborhood entropy, density ratios, local dimension, and manifold rather than only centroid distances.

One proposed **distribution dilution** model is

$$
p_i^{(\delta)}(z)=(1-\delta_i)p_i(z)+\delta_i\sum_{j\ne i}Q_{ij}p_j(z),
$$

with a separate proposal to make the flip-selection probability $\eta_i(z)$ increase with local ambiguity. These are conceptual extensions; the implemented mesh generator uses homothetic support inflation and a uniform fixed flip budget instead.

Open representation failure modes already discussed: false positive SupCon pairs from shared wrong labels; false negative pairs between legitimately overlapping classes; class collapse; augmentation erasing noise-relevant information; unreliable high-dimensional density estimates; ambient Euclidean distance differing from manifold distance; and treating annotation context as a nuisance when it actually explains the noise.

## 4. Phase 1: supervised clustering VAEs

### Dataset decision and architecture

The original idea included CIFAR-100 evaluation with the same categories as CIFAR-10. CIFAR-100 does not contain a subset matching all ten CIFAR-10 categories. After discussing explicit mappings, the final decision was **CIFAR-10 only**, with no invented mapping. Optional CIFAR-100 code is disabled by default.

The normal phase-1 pipeline trains on all **50,000 official CIFAR-10 training images** and analyzes the **10,000 official test images**, retaining native sample IDs and class annotations. The convolutional encoder has configurable width, GroupNorm, and a default 32D latent; the decoder reconstructs RGB values in $[0,1]$. A label-prediction head acts on posterior means.

### InfoVAE and Fisher criterion

The Gaussian baseline uses $q(z\mid x)=\mathcal N(\mu,\operatorname{diag}(e^{\mathrm{logvar}}))$ and

$$
\mathcal L=R+\gamma_t\left[(1-a)\,\mathrm{KL}(q\|p)+(a+\lambda-1)\,\mathrm{MMD}^2(q(z),p(z))\right]
+\lambda_{\mathrm{clust}}\mathcal C+\lambda_{\mathrm{cls}}\mathrm{CE}(\mathrm{head}(\mu),y).
$$

$R$ is summed squared pixel error averaged over images; $\gamma_t$ is KL/regularizer warmup. MMD uses an IMQ kernel on posterior samples. With Fisher clustering, $\mathcal C=W/(B+\epsilon)$, comparing within-class scatter with class-center scatter. Class groups have equal weight; a one-class batch has zero Fisher penalty. The auxiliary classifier discourages collapse.

**Terminology correction:** FVAE means **Fisher VAE**, not FactorVAE. `phase1_fvae` is an FVAE-inspired convolutional adaptation with $\beta\mathrm{KL}$ instead of the InfoVAE term. It is not claimed to reproduce the paper's complete objective exactly. Label-based Fisher and classification terms are also explicit supervised additions to InfoVAE.

### Contrastive replacement

`phase1_contrastive` replaces the Fisher training penalty with single-view supervised contrastive loss on normalized posterior means. Same-class peers are positives; self-pairs are excluded; the positive log probabilities are averaged outside the logarithm. Temperature is 0.1 by default, and anchors without a positive peer are skipped. There is no added projection head or augmentation branch in this ablation. Reconstruction, auxiliary classification, and test Fisher diagnostics remain available.

### Quasi-Gaussian candidate

`phase1_quasi_gaussian` uses independent Student-t marginals for posterior and prior, with $\nu=8$ in the experiment. This is the explicitly chosen heavier-tailed candidate for the request to relax Gaussian shape, rather than a claimed implementation of a uniquely defined “quasi-Gaussian VAE.”

$$
\mathrm{scale}(x)=e^{\mathrm{logvar}(x)/2}\sqrt{\frac{\nu-2}{\nu}},\qquad \nu>2.
$$

Thus the posterior variance remains $e^{\mathrm{logvar}}$ and the prior variance remains one. Gaussian KL stays analytic. Student-t KL uses analytic posterior entropy and a four-sample estimate of expected prior log density; finite Monte Carlo estimates can be negative and are not clipped. Its MMD uses the matched Student-t prior. Evaluation uses deterministic encoder means.

### Class statistics and the meaning of impurity

The callback exports posterior means/log variances, predictions, reconstruction errors, class moments, and pairwise matrices. For class $c$,

$$
m_c=E[\mu\mid c],\qquad
S_c=\operatorname{Cov}(\mu\mid c)+E[\operatorname{diag}(e^{\mathrm{logvar}})\mid c].
$$

After shrinkage/ridge regularization,

$$
D_{cd}=(m_c-m_d)^\top\left[\tfrac12(S_c^{\mathrm{reg}}+S_d^{\mathrm{reg}})\right]^{-1}(m_c-m_d),\qquad
I_{cd}=\frac1{1+D_{cd}}.
$$

$D$ is **Fisher discriminant separation**, not Fisher–Rao geodesic distance. $I$ is a heuristic similarity/impurity proxy, not a calibrated overlap or annotation-error probability. Missing-class masks are explicit, and generation rejects incomplete statistics. These calculations use original latent coordinates, never t-SNE coordinates. Student-t moment summaries remain valid finite-variance summaries, but a later Gaussian likelihood is still an approximation to a class distribution.

Sources: `src/models/components/cluster_vae.py`; `src/models/phase1_module.py`; `src/utils/loggers/latent_analysis.py`; `src/utils/latent_statistics.py`; `docs/phase1_vae.md`.

## 5. Completed VAE comparison

The approved comparison used **three 10-epoch runs**, full CIFAR-10 training, seed 42, the same architecture/common settings, and **final-epoch weights**. Early “best total loss” selection was corrected because warmup changes that loss scale and would compare different effective training budgets.

| Condition | Clean auxiliary-head accuracy | Gaussian pixel noise, std 0.1 | Salt/pepper, 10% | Original-latent cosine silhouette | Clean reconstruction MSE |
|---|---:|---:|---:|---:|---:|
| Fisher / Gaussian | 59.61% | 56.10% | 49.65% | -0.01424 | 0.013537 |
| Contrastive / Gaussian | **61.75%** | **57.72%** | 47.38% | **0.02778** | 0.013697 |
| Contrastive / Student-t, df 8 | 59.69% | 55.35% | 47.36% | 0.02670 | 0.013886 |

The contrastive Gaussian candidate improved clean accuracy by **2.14 percentage points** and cosine separation, but lost **2.27 points** on salt/pepper corruption. Student-t did not improve the tested input robustness. These are one-seed, short-budget results; input perturbation robustness does not establish robustness to incorrect training labels. Silhouette uses a stratified 2,000-point sample in the original 32D representation; accuracy uses all 10,000 test images.

The earlier 100-epoch run is a separate reference, not an equal-budget baseline:

- `outputs/phase_1_2026-11-03_14-56-05/checkpoints/epoch_098.ckpt`
- Test-only 3D re-export: `test_3d_2026-11-03_15-55-55/visualizations/test_joint_tsne.html` inside that run.
- Matched runs, CSV/JSON, final weights, plots, and gallery: `outputs/phase_1_comparison_2026-11-03_17-04-34/`.

## 6. Phase 2: two implemented latent-noise schemes

### A. Fisher-impurity and Gaussian-likelihood scheme

`src.phase2` reads **training** latent clouds and distributions. It selects an exact rounded global flip budget uniformly without replacement, then samples a different destination class with weights based on pairwise Fisher impurity and, in instance-dependent mode, the point's Gaussian likelihood under competing classes. Self-transitions are excluded. A class-conditional option omits the point-specific likelihood. It saves original/noisy labels, corruption masks, conditional weights, transition counts, and provenance.

This creates a noisy annotation artifact; it does not automatically train a downstream classifier.

### B. Inflated empirical clouds with KDE

The later generator, `src.induce_mesh_noise`, freezes the **contrastive Gaussian** VAE and encodes all official training images. In original 32D posterior-mean space, it inflates class support about the empirical mean:

$$
v_i=m_c+s(z_i-m_c).
$$

Scaling all support points gives an exact implicit homothetic convex hull. Facets are not enumerated in 32D. Queries remain at their original latent coordinates. A boundary alone does not define a density, so the implemented likelihood is an equal-component Gaussian KDE on inflated support:

$$
p_s(z\mid c)=\frac1{n_c}\sum_{i:Y_i=c}\mathcal N(z;v_i,H_c),\qquad
H_c=(s h_c)^2 S_c^{\mathrm{reg}},\quad h_c=b\,n_c^{-1/(D+4)}.
$$

Here $S_c$ is the covariance of posterior means, unlike the total posterior covariance used by the earlier Fisher diagnostic. Posterior variances are saved but do not enter this KDE. Class priors are uniform. Gaussian kernels have full support: there is **no hard hull-membership gate**.

Soft labels are assigned to **every sample first**:

$$
q_i(c)=\operatorname{softmax}_c\left[\log p_s(z_i\mid c)/\tau\right].
$$

The generator then selects exactly $\lfloor rN+0.5\rfloor$ samples uniformly and draws replacement labels from $q_i$ conditioned on being different from the known clean label. Log-space normalization prevents underflow. Unselected hard labels stay unchanged, while their soft labels are also retained.

**Completed artifact:** scale **1.5**, flip rate **70%**, seed **42**, all **50,000** training images, exactly **35,000 changed labels**. Output: `outputs/phase_2_mesh_contrastive_scale1p5_noise70_seed42/`.

The saved mean soft probability on the original clean class is **0.98672**, with mean soft entropy **0.05248 nats**. Consequently, forcing a 70% flip budget often conditions on very small alternative-class mass. The artifact is a controlled corruption model; it should not be interpreted as 70% naturally ambiguous images. Inflation changes destination weights, while the total flip count is separately imposed. KDE scores include each training point's own component, so they are in-sample rather than held-out density estimates.

Sources: `docs/mesh_noise.md`; `src/data/components/label_noise/{latent,mesh}.py`; the artifact `manifest.json`.

## 7. Learning to correct labels: two bilevel formulations

Let $h=\phi(x)$ be a representation, $f_w$ a main classifier, and $g_\alpha(h,\widetilde y)$ a correction network returning soft labels. The implemented corrector embeds the observed integer label in a learned 128D vector, concatenates detached features, and uses a tanh MLP plus softmax.

**Correction to the early sketch:** the implemented corrector receives the **observed annotation**, not the main classifier's argmax as a substitute annotation. Main predictions and corrected probabilities are distinct quantities. A learned label embedding supplies differentiable parameters, but does not by itself enforce a semantic metric among labels.

### Differentiable lookahead / meta-gradient reading

The formulation in [[Meta-Label Correction]] assigns $\alpha$ to the upper/meta problem and $w$ to the lower/main problem:

$$
G(w,\alpha)=E_{D_{\mathrm{weak}}}\,\mathrm{CE}(g_\alpha(h,\widetilde y),f_w(x)),\qquad
F(w)=E_{D_{\mathrm{clean}}}\,\mathrm{CE}(y,f_w(x)),
$$

$$
\min_\alpha F(w^*(\alpha)),\qquad w^*(\alpha)\in\arg\min_w G(w,\alpha).
$$

Solving the lower problem for every meta-update is expensive. A one-step approximation is $w'=w-\eta\nabla_wG(w,\alpha)$. Treating the starting $w$ as fixed for that step,

$$
\nabla_\alpha F(w')=-\eta\,[\nabla^2_{w\alpha}G(w,\alpha)]^\top\nabla_{w'}F(w').
$$

This requires a mixed Hessian-vector product, not construction of a dense Hessian. If $F$ also explicitly depends on $\alpha$, its direct partial derivative must be included.

For $k$ steps, with $J_t=\partial w_t/\partial\alpha$ and a parameter-independent diagonal learning-rate matrix $\Lambda_t$,

$$
J_{t+1}=(I-\Lambda_tH_{ww,t})J_t-\Lambda_tH_{w\alpha,t},\qquad
\nabla_\alpha F(w_k)=J_k^\top\nabla_wF(w_k).
$$

The stored reading also proposes a low-memory approximation to propagated meta-gradients; see the equation-(6) image in [[Meta-Label Correction]]. Its assumptions and approximation error still need to be made explicit and tested. This differentiable-unrolling/k-step method is a reading/proposal, **not the optimizer currently implemented as EBOMLC**.

### Implemented EBOMLC: first-order gradient-difference barrier

`src.optim.ebomlc.EBOMLC` follows the reviewed first-order update convention. Its upper loss defaults to NLL of a mixture of classifier and corrector **probabilities** on clean anchors; its lower loss is noisy-sample soft-label cross-entropy. With $\rho=0.2$ by default,

$$
F(w,\alpha)=E_{D_{\mathrm{clean}}}\left[-\log\{\rho\,p_w(y\mid x)+(1-\rho)g_\alpha(y\mid h,y)\}\right].
$$

Using original parameters for the final update,

$$
\begin{aligned}
w_1&=w-\eta_{\mathrm{inner}}\nabla_wG(w,\alpha),\\
dQ&=\nabla G(w,\alpha)-\nabla G(w_1,\alpha),\\
\beta&=\xi\max\left(\frac{\delta\|dQ\|^2-\nabla_wF\cdot dQ_w}{\|dQ\|^2+\epsilon},0\right),\\
d_w&=\nabla_wF+\beta dQ_w,\qquad
d_\alpha=\nabla_\alpha F+\beta dQ_\alpha.
\end{aligned}
$$

The denominator uses both main and meta components of $dQ$; the alignment dot product uses the main component. The temporary lookahead is restored before applying the outer SGD/Adam updates. No differentiation through $w_1$ or higher-order autograd graph is constructed. Dropout random draws are replayed and lookahead buffers isolated so stochastic changes do not masquerade as a gradient difference.

Reference-code differences were explicitly reviewed: raw descent directions versus doubly learning-rate-scaled displacements, restoring lookahead weights, barrier alignment, unsafe parameter mutations, feature-extractor conventions, and mixing logits with probabilities. `upper_loss_mode=reference_logits` reproduces that upper-loss convention only; it does not reproduce every reference update quirk.

Current execution scope: Lightning manual optimization, one full-precision device, no gradient accumulation or AMP integration. Clean anchors drive optimization; the hidden clean labels of noisy samples are diagnostics only. Tests check that changing those hidden labels does not change parameter updates.

Sources: `docs/ebomlc.md`; `src/models/ebomlc_module.py`; `src/optim/ebomlc.py`; `src/models/components/label_correction.py`.

## 8. Downstream data protocol and completed correction runs

The artifact-based learner reserves **100 clean anchors and 500 validation images per class** from official CIFAR-10 training data:

| Split | Images | Role |
|---|---:|---|
| Noisy training | 44,000 | Optimization using saved hard noisy labels |
| Clean anchors | 1,000 | Trusted upper-objective supervision |
| Clean validation | 5,000 | Checkpoint selection and later diagnostic analysis |
| Official clean test | 10,000 | Classifier evaluation after training |

The training subsets are disjoint and stratified by true class. The full artifact has exactly 70% flips; the noisy-training subset has **69.977%**, and validation's saved observed labels have **70.84%** flips. Clean validation targets still score/select the models. Saved soft labels from noise induction are not silently substituted for the downstream optimizer's learned targets.

The older generic CIFAR adapter concatenated official train/test pools before resplitting. The newer artifact-based experiments use the official separation. Results from those adapters must not be conflated.

### Compact CNN with raw-pixel correction features

The first downstream learner used a width-16 image CNN and flattened normalized pixels for the corrector. It was extended from 50 to **200 total epochs** with CSV/W&B logging and recovery checkpoints. The 50-epoch official classifier test accuracy was **31.12%**; reusing the same test split after continuation is a second evaluation, not a newly unseen test set.

Frozen **final epoch-200** inference on 44,000 noisy-training samples gave:

| Quantity | Result |
|---|---:|
| Observed-label accuracy | 30.0227% |
| Corrected-label accuracy | 37.3114% |
| Main-classifier accuracy | 34.4659% |
| Net correction gain | +7.2886 percentage points |
| Originally corrupted labels repaired | 6,448 / 30,790 = 20.94% |
| Originally clean labels damaged | 3,241 / 13,210 = 24.53% |
| Validation corrected-label accuracy | 36.54% |

The corrected-label accuracy gain has a paired bootstrap 95% interval of approximately **6.87 to 7.70 points**. A validation-selected checkpoint, separately analyzed at epoch 178, is a sensitivity check rather than the final checkpoint.

The correction/impurity study distinguishes observed-label groups from true-class groups. In the final checkpoint, observed-group impurity versus repair recall had Spearman $\rho=0.7091$, permutation $p=0.027$, but BH-adjusted $q=0.05595$ across six associations. That does not pass a 0.05 adjusted threshold. The class-adjusted image soft-entropy association had a small negative effect (95% interval about -0.043 to -0.028), despite a small adjusted $q$. Aggregate correlations neither establish causation nor imply improvement for every true class.

Source: `outputs/ebomlc_correction_impurity_epoch200/summary.json` and `report.html`.

### Frozen ImageNet ResNet-18 features

A fresh 200-epoch run used a frozen ImageNet ResNet-18, pooled 512D features, a trainable linear classifier, and the feature/label MLP corrector. Backbone parameters and BatchNorm statistics were frozen. Complete CIFAR images were resized to 224×224 and ImageNet-normalized. Features were cached without labels entering extraction.

For the **final epoch-200 checkpoint**, frozen inference gave:

| Quantity | Noisy training, 44,000 | Validation, 5,000 |
|---|---:|---:|
| Observed-label accuracy | 30.02% | 29.16% |
| Corrector accuracy | 82.15% | **81.30%** |
| Classifier accuracy | 81.12% | 80.78% |
| Corrupted-label repair recall | 79.30% | 78.51% |
| Clean-label retention | 88.81% | 88.07% |

Validation repaired **2,781/3,542** corrupted labels and damaged **174/1,458** originally clean labels. The corrector's **+0.52-point** validation advantage over the classifier has paired 95% interval **-0.18 to +1.24 points** and McNemar $p=0.183$. Corrector ECE with ten bins is **13.23%**. Thus the large gain over noisy annotations does not establish an advantage over the strong classifier, and confidence remains imperfectly calibrated.

The separate **official classifier test accuracy is 81.10%**, from validation-selected `epoch_061.ckpt`, not from the final epoch-200 corrector analysis. No observed noisy test annotations were manufactured, and this is not a reported corrector test accuracy. The earlier selected checkpoint also predates the later precision-policy change.

At validation pair support at least 30, 33 of 90 directed off-diagonal pairs qualify. Selected extremes:

- **Ship → automobile:** 38/40 repaired, 95.0%; the classifier also achieves 95.0%.
- **Deer → horse:** 20/34 repaired, 58.8%, versus 73.5% classifier accuracy; ten remain horse, four become another wrong class.

These are selected descriptive extremes with unadjusted pair intervals. Persistent corrected-class confusions include dog/cat and deer/horse. Representation and external pretraining changed substantially from the compact-CNN experiment; that comparison alone cannot isolate the optimizer's contribution.

Source: `outputs/resnet18_corrector_validation_epoch200/report.json`; `docs/corrector_validation.md`.

## 9. Visualization, attribution, and correction geometry

### VAE viewers: 3D t-SNE and empirical hulls

The test projection was changed from 2D to **3D** and rerun from saved weights. Annotated point clouds, projection coordinates/settings, PNGs, Plotly JSON, and offline HTML are saved. Viewer implementations live under `src/utils/viz/`; `src.utils.latent_viewer` remains a compatibility entry point.

The graph textbox switches among embedded figures or registered JSON paths; a file picker imports other local Plotly JSON. The comparison gallery includes the three matched conditions and the separately marked older reference.

The geometry evolved from a quadratic envelope to the requested **distribution-free convex hull**:

- Default is visible exact hulls at **100% coverage**, with quadratic smoothing **off**.
- The outer hull is the smallest convex enclosure of retained observed points, with no padding. Its surface area/volume are recorded.
- A 50–100% coverage slider trims sparse points using the k-th-neighbor radius, $k=\min(N-1,\max(3,\lceil\sqrt N\rceil))$, with stable ties.
- Reduced coverage uses a fixed nonparametric ordering, yielding nested hulls. This is not a global minimum-area search over every possible subset.
- Optional second-degree smoothing is a separate quadratic approximation. It no longer determines raw point retention.
- Five inward layers use opacities **0.2, 0.325, 0.45, 0.575, 0.7**. These are visual cues, not estimated density contours.

Camera and class visibility survive graph/coverage changes. Degenerate classes are reported rather than inflated with fabricated volume. Each t-SNE is fitted separately; absolute axes and apparent volumes are not comparable across fits. Display hulls do not drive noise induction.

### Grad-CAM and the validation dashboard

Hook utilities were integrated into `src/models/utils/`, with a reusable `GradCAM` module that preserves model state and gradient buffers and cleans up hooks. Initial compact-CNN maps explained the classifier only. The ResNet analysis adds **actual corrector CAMs**, differentiating its own chosen logit through frozen encoder activations while fixing the observed label.

ResNet maps use `backbone.layer4.1`, native 7×7 maps resized to full images. The 0.6-threshold ROI and normalized overlays summarize positive attribution; they are not segmentation ground truth or calibrated confidence.

The best/worst pair study used 16 random images per pair and compared masking the top 20% CAM pixels with equal-size random masks. CAM-minus-random logit-drop intervals included zero for both pairs: approximately **[-0.43, 3.46]** for ship → automobile and **[-0.97, 1.59]** for deer → horse. It did not establish superior faithfulness over random masking or a causal repair mechanism.

The local dashboard supports confusion/label-noise matrices, class and pair filtering, sample IDs, CAMs, probability bars, repair/damage cohorts, confidence errors, and export. Accept/reject/uncertain reviews are checkpoint-specific browser data; they do not silently change training labels or retrain a network. The launcher is `Open corrector dashboard.cmd`; the service must actually be running at `http://127.0.0.1:8767`.

### Validation latent atlas and native gradients

The atlas uses only the **5,000 validation samples**, with 500 true-class examples each. It contains two separate representations:

| Representation | Projection | Saved sampled trustworthiness |
|---|---|---:|
| Corrector's frozen ResNet features, 512D | PCA to 50D, then fixed 3D t-SNE | 0.926 |
| Original noise-generation VAE means, 32D | All 32 PCA dimensions, then fixed 3D t-SNE | 0.863 |

Feature PCA retains 67.89% variance. Unlike the VAE viewer's adjustable coverage, this atlas uses exact hulls of **all 500 projected points per true class**, with no inflation, trimming, or smoothing. Pair filtering does not refit coordinates or restrict the hull to only the selected corrupted pair. Hull visibility and class points are independently controllable.

Native corrector directions are $g=\partial s/\partial h$ in **512D**, for corrected-class, true-class, observed-class, or corrected-minus-observed logit targets. Positive direction increases the chosen score; it is not automatically an optimization trajectory. The margin gradient is zero when corrected and observed classes coincide. The corrector does not consume VAE latents, so corrector-gradient controls are disabled in that context view.

Since fitted t-SNE has no native out-of-sample transform, its arrows use PCA and a local ridge affine map fitted to up to 96 neighbors. They are approximate push-forwards, not exact gradients with respect to t-SNE coordinates. Native norm, PCA-retained norm, local fit/PRESS diagnostics, and original-space class-center alignment are exposed. Outcome colors use known ground truth and do not prove that following an arrow repairs a label.

### Exact classifier boundary with Oxy as the plane

For the frozen-feature linear classifier, selecting true class $a$ and observed class $b$ gives

$$
d=w_a-w_b,\quad c=b_a-b_b,\quad n=d/\|d\|,\qquad d^\top h+c=0.
$$

The origin lies on this plane; two orthonormal tangent PCA axes span X/Y and $n$ is Z. Consequently,

$$
Z=\frac{\ell_a(h)-\ell_b(h)}{\|w_a-w_b\|},\qquad
g_{3D}=[u^\top g,v^\top g,n^\top g].
$$

Oxy is the **exact pairwise classifier equal-logit plane**. It preserves the whole normal component but only two tangent directions. It is not the nonlinear corrector's surface or the complete ten-class decision boundary. Projecting highlighted points/arrows onto Oxy changes their display coordinates only; gradients remain evaluated at the original features. Native vectors, plane/basis/origin, distances, and checkpoint identities can be exported.

Sources: `docs/{gradcam,resnet18_cam,corrector_validation,corrector_latent}.md`; `src/utils/classifier_boundary.py`; `outputs/resnet18_corrector_validation_epoch200/latent/`.

## 10. Failures, corrections, and reproducibility limits

| Issue encountered | Resolution or present consequence |
|---|---|
| Ambiguous “FVAE” and Fisher “metric” | Fisher VAE adaptation; Fisher discriminant proxy explicitly distinguished from Fisher–Rao distance and real error probabilities |
| CIFAR-100 requested with identical CIFAR-10 categories | Final experiment uses CIFAR-10 only; no invented cross-dataset mapping |
| VAE checkpoint selection during warmup | Matched comparison uses final-epoch weights; old 100-epoch reference stays separate |
| Gaussian-shaped display imposed by smoothing/retention | Default exact hulls; nearest-neighbor trimming; smoothing opt-in |
| Main EBOMLC learning rate 0.1 diverged | Replay identified a finite gradient near $1.71\times10^{24}$ whose float32 squared norm overflowed, causing NaN barrier terms |
| Overflow and unstable updates | Barrier norms/dots accumulate in float64; finite-gradient checks; resumed main LR 0.01 and optional group norm limit 5 |
| Recovery is not an identical replay | Epoch-22 stabilized resume changed the schedule; old checkpoints did not preserve private loader RNG streams. Provenance was recorded |
| TF32 bulk-cache versus single-image CAM differences | Strict-float32 cache signature/extraction and attribution consistency checks; precision policy changed after 75 completed ResNet epochs |
| Storage full / intermittent E: atomic replacement errors | Active resumed runs/caches were moved to C: temporary storage and exposed through workspace junctions |
| Source-artifact access on this audit | Both temporary-storage run junctions currently fail to resolve. Saved analysis reports remain readable; source paths must be located/restored before promising a live dashboard or exact rerun. This observation does not establish that checkpoints were deleted |
| Stale theory citations | Some older survey notes contain search-result identifiers instead of public bibliographic URLs. Do not promote those placeholders to verified references |

Source checkpoint hashes, sample IDs, manifests, resolved Hydra configs, requirements snapshots, recovery records, and test/export identities were used throughout. The final ResNet analysis is pinned to SHA-256 `0bb4f02ba4973851934fa7ea6e0cb875bc62b97a56e1207e14e176b6b3f10ea5`.

Verification already performed during implementation includes graph probabilities/seeds, corruption budgets and self-exclusion, finite objective gradients, variance scaling, checkpoint round trips, hidden-label non-use, optimizer lookahead restoration and numerical overflow cases, analytic hull containment/area, native-ID alignment, finite-difference gradients, boundary-chain-rule checks, and browser interactions. The VAE hull change passed 36 focused geometry/browser/pipeline checks. These checks validate mechanics; they do not establish a scientific hypothesis. This documentation update does not claim a fresh full-suite or training run.

## 11. What remains open

### Scientific and theoretical questions

- [ ] **Identify the contribution of correction itself.** On matched frozen features/splits, compare noisy CE, clean-anchor-only learning, a classifier baseline, a corrector ignoring the observed label, standard differentiable one-step meta-learning, and EBOMLC. The current ResNet corrector/classifier validation difference is inconclusive.
- [ ] **Formalize the noise channel and identifiability assumptions.** Decide what trusted labels, repeated labels, or restrictions on $T(x)$ are assumed. A known synthetic generator is not recovery of an unknown real annotator process.
- [ ] **Validate the November 29 efficient meta-gradient approximation.** Specify gradient/Hessian conventions and learning-rate assumptions; compare exact small-model unrolling/HVPs, truncated k-step approximations, and the distinct first-order EBOMLC update.
- [ ] **Test the locality hypothesis.** Does better class separation remove useful ambiguity or within-class modes? Compare Fisher/SupCon with neighborhood-preserving and conditional objectives, including encoder freezing and self-supervised initialization.
- [ ] **Separate selection from destination structure.** Compare uniform fixed-budget corruption with genuinely overlap-dependent selection at matched realized noise. Study how scale, bandwidth, temperature, and rate interact; avoid interpreting forced flips as natural ambiguity.
- [ ] **Separate ambiguity, corruption, and uncertainty.** High clean-label entropy or class overlap can be legitimate ambiguity. Posterior variance, KDE overlap, observed-label impurity, and label-error probability are different objects.

### Experimental design and statistical questions

- [ ] Run multiple seeds and broader noise-rate/structure/anchor-size grids. The three VAE conditions and downstream studies do not provide population-level or multi-seed uncertainty.
- [ ] Isolate pretraining/backbone effects before attributing the compact-CNN-to-ResNet improvement to label correction or the optimizer.
- [ ] Cross-fit representation/density estimation to quantify self-inclusion and oracle-label effects. The supervised VAE generator used full clean official training labels, including images later assigned to downstream anchor/validation subsets. This is an oracle synthetic construction, not a label-free representation estimate.
- [ ] Freeze modeling decisions before another final holdout evaluation. Official CIFAR-10 test diagnostics were viewed repeatedly during VAE development; the downstream validation set also informed explanations/pair rankings. Direct loss non-use alone does not eliminate researcher selection effects.
- [ ] Measure noise detection AUROC/AUPRC, transition/channel recovery, calibration/NLL/Brier, class/subgroup disparities, repair precision/recall, and damage, rather than only overall accuracy.
- [ ] Revisit impurity/repair associations with adequate independent units, multiplicity control, and additional seeds. Ten class-level observations, dependent class-pair cells, and selected pair extremes cannot justify a general monotonic rule.
- [ ] Test on real annotation noise, such as a human-noise benchmark, and on noise-model mismatch; broad survey methods are not yet implemented experimental baselines here.

### Geometry, attribution, and engineering questions

- [ ] Compare density models/nonparametric overlap measures and dimensionality/bandwidth sensitivity. A 32D KDE with in-sample components can be sharply peaked and poorly calibrated.
- [ ] Treat Student-t as an unresolved alternative, not a successful robustness fix. Test other degrees of freedom and label-noise settings; match later likelihood assumptions to the intended class-density model.
- [ ] Quantify local arrow reliability and actual finite feature perturbations before interpreting projected directions as corrective motion. Pairwise classifier geometry is not a corrector decision surface.
- [ ] Strengthen attribution checks with larger random samples and suitable controls. Current occlusion intervals include zero; CAMs and ROI boxes do not validate causal object localization.
- [ ] Restore/persist source checkpoints and feature caches outside temporary directories, repair affected junctions, and verify hashes before restarting analysis services.
- [ ] Add AMP/distributed/accumulated-gradient support only with optimizer-specific correctness checks; it is currently outside the supported integration.

These are pending work items and proposed next checks, not completed experiments.

## 12. Source map and replay entry points

All source/artifact paths below are relative to the repository root given at the top. Read manifests and resolved configs before replaying old runs; two run junctions currently point to unavailable temporary locations.

| Area | Main files |
|---|---|
| Graph/random noise | `src/data/components/label_noise/classification.py`, `docs/label_noise.md` |
| VAE models | `src/models/components/cluster_vae.py`, `src/models/phase1_module.py`, `configs/model/phase1_*.yaml` |
| Latent export/statistics | `src/utils/loggers/latent_analysis.py`, `src/utils/latent_statistics.py` |
| VAE ablation and viewer | `src/compare_vae.py`, `src/utils/viz/`, `docs/phase1_vae.md` |
| Latent corruption artifacts | `src/phase2.py`, `src/induce_mesh_noise.py`, `docs/mesh_noise.md` |
| Bilevel optimizer and learner | `src/optim/ebomlc.py`, `src/models/ebomlc_module.py`, `docs/ebomlc.md` |
| Artifact splits / frozen features | `src/data/datamodule/`, `src/models/components/frozen_resnet.py` |
| Correction statistics | `src/analyze_correction.py`, `src/utils/correction_statistics.py` |
| Attribution and validation UI | `src/analyze_resnet_corrector.py`, `src/validate_corrector.py`, `src/models/utils/`, `docs/corrector_validation.md` |
| Native gradients / boundary plane | `src/prepare_corrector_latent.py`, `src/utils/corrector_latent.py`, `src/utils/classifier_boundary.py`, `docs/corrector_latent.md` |

```powershell
# Every Python command runs from the repository root in its own Conda environment.
conda run --no-capture-output --prefix ./venv python -m src.compare_vae --epochs 10
conda run --no-capture-output --prefix ./venv python -m src.utils.viz.comparison --comparison-dir outputs/phase_1_comparison_2026-11-03_17-04-34

# Independent Fisher-impurity generator, requiring a complete training latent export.
conda run --no-capture-output --prefix ./venv python -m src.phase2 --phase1-dir outputs/phase_1_2026-11-03_14-56-05 --noise-rate 0.2 --seed 42

# A fresh learner run; does not imply the old temporary-storage run can be resumed.
conda run --no-capture-output --prefix ./venv python -m src.train experiment=ebomlc_resnet18_wandb
```

These commands are reference entry points, not actions performed by this note update. Existing corruption/report outputs are intentionally protected against accidental overwrite by their respective tools.

### Literature anchors recorded in this project

- [Efficient Bilevel Optimization for Meta Label Correction in Noisy Label Learning](https://arxiv.org/abs/2605.17833); reviewed reference implementation at commit [3b273fec4e13f839e55bc8069dc159a2ba0ae49c](https://github.com/hoanganhknk/EBOMLC/tree/3b273fec4e13f839e55bc8069dc159a2ba0ae49c).
- [InfoVAE](https://arxiv.org/abs/1706.02262).
- [FVAE: a regularized variational autoencoder using the Fisher criterion](https://doi.org/10.1007/s10489-022-03422-6).
- [Supervised Contrastive Learning](https://arxiv.org/abs/2004.11362).
- [Grad-CAM](https://arxiv.org/abs/1610.02391).

The separate survey notes contain additional candidate methods and theory. Their presence is a reading trail, not evidence that every cited method was implemented, reproduced, or newly verified in this consolidation.

## 13. Original scratch note and progress ledger

The original note contained:

> To do 19-10:
> - Initialize git project (Done)
> - Embed a structured type of label noise -> Stru

Progress since that scratch note:

- [x] Initialize the project and configurable data/noise interfaces.
- [x] Implement persistent graph-structured corruption and effective-transition diagnostics.
- [x] Train/export clustering VAEs; compare Fisher, contrastive, and the Student-t candidate.
- [x] Export 3D annotated test clouds and selectable empirical-hull viewers.
- [x] Generate reproducible training-only latent/Fisher and inflated-cloud KDE noise artifacts.
- [x] Implement first-order EBOMLC, correction metrics, controlled splits, recovery, and completed compact-CNN/ResNet studies.
- [x] Analyze correction/impurity, actual corrector CAMs, validation pair geometry, native gradients, and an exact pairwise classifier boundary.
- [ ] Resolve the research questions in section 11 with controlled experiments and explicit assumptions.
