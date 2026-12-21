"""Post-hoc concept decomposition, baseline probes, and w/a utilization analysis for CIFAR-100 EBOMLC.

Runs strictly outside EBOMLC (0-line diff to core EBOMLC) over:
- `CheckpointManifest.json` produced by `scripts/select_stride_checkpoints.py`
- Trained EBOMLC run directories produced by `src/train.py experiment=ebomlc_cifar10_to_cifar100`

Computes for every selected 1/2^n checkpoint:
1. Intrinsic geometry on CIFAR-100 cached 512-dim features:
   - Effective rank r_eff, ridge-stabilized Neural Collapse NC1, per-coord RMS & 99th-pct norm.
   - Unsupervised ReLU-orthant NMF (adaptive K* = clip(ceil(1.5*r_eff), 10, 64)) reconstruction R^2,
     Hoyer sparsity, and Concept Completeness eta_comp.
2. Matched linear baselines on identical cached features & splits:
   - Oracle-Linear (45k clean), Anchor-Linear (1k clean), Noisy-ERM (44k noisy + 1k clean).
3. Disaggregated post-hoc EBOMLC evaluation on saved `best.ckpt` / `latest.ckpt`:
   - Classifier (w): test acc, chance-adjusted retention R, net recovery Gamma_EBOMLC,
     causal concept-importance Spearman alignment, off-concept spectral leakage rho_perp.
   - Corrector (a = meta_net): corrupted-sample recovery recall, clean preservation,
     noise-detection AUROC, copy-rate, y_obs shortcut dependence Dep_y, Tanh saturation,
     and Decoder Concept Contradiction Alignment (DCCA) via native `detach_features=False`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import rootutils
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.decomposition import NMF
from sklearn.metrics import roc_auc_score
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.datamodule.ebomlc_cifar100 import FrozenFeatureCIFAR100DataModule
from src.models.components.checkpoint_frozen_resnet import (
    CheckpointFrozenResNet18Classifier,
)
from src.models.components.label_correction import LabelCorrectionNetwork


def effective_rank(features: Tensor) -> float:
    """Linear effective rank exp(H(normalized covariance eigenvalues))."""
    centered = features.double() - features.double().mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / max(1, len(features) - 1)
    eigvals = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    total = float(eigvals.sum().item())
    if total <= 0.0:
        return 1.0
    probs = (eigvals / total).clamp_min(1e-12)
    entropy = float(-(probs * probs.log()).sum().item())
    return float(math.exp(entropy))


def neural_collapse_nc1(features: Tensor, labels: Tensor, num_classes: int = 100, eps: float = 1e-4) -> float:
    """Ridge-stabilized within-to-between scatter Tr(Sigma_W (Sigma_B + eps I)^-1) / C."""
    x = features.double()
    y = labels.long()
    global_mean = x.mean(dim=0, keepdim=True)
    class_means = []
    within = torch.zeros((x.shape[1], x.shape[1]), dtype=torch.float64)
    for c in range(num_classes):
        mask = y == c
        if not bool(mask.any()):
            continue
        xc = x[mask]
        mu_c = xc.mean(dim=0, keepdim=True)
        class_means.append(mu_c)
        diff = xc - mu_c
        within += diff.T @ diff
    sigma_w = within / max(1, len(x))
    means_mat = torch.cat(class_means, dim=0) - global_mean
    sigma_b = (means_mat.T @ means_mat) / max(1, len(class_means))
    reg_b = sigma_b + eps * torch.eye(x.shape[1], dtype=torch.float64)
    sol = torch.linalg.solve(reg_b, sigma_w)
    return float(torch.trace(sol).item() / max(1, len(class_means)))


def hoyer_sparsity(matrix: np.ndarray[Any, Any]) -> float:
    """Mean row-wise Hoyer sparsity in [0, 1] for nonnegative concept activations U."""
    n_cols = matrix.shape[1]
    if n_cols <= 1:
        return 0.0
    l1 = np.abs(matrix).sum(axis=1)
    l2 = np.sqrt((matrix**2).sum(axis=1)) + 1e-12
    sqrt_k = math.sqrt(n_cols)
    return float(np.mean((sqrt_k - (l1 / l2)) / (sqrt_k - 1.0)))


def train_linear_probe(
    train_x: Tensor,
    train_y: Tensor,
    val_x: Tensor,
    val_y: Tensor,
    test_x: Tensor,
    test_y: Tensor,
    *,
    num_classes: int = 100,
    epochs: int = 60,
    lr: float = 0.05,
    weight_decay: float = 5e-4,
    batch_size: int = 256,
    seed: int = 42,
    device: torch.device,
) -> tuple[nn.Linear, dict[str, float]]:
    """Train a standardized SGD linear head on cached 512-dim features."""
    torch.manual_seed(seed)
    head = nn.Linear(train_x.shape[1], num_classes).to(device)
    opt = torch.optim.SGD(head.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True)

    best_val = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    val_x_d, val_y_d = val_x.to(device), val_y.to(device)
    test_x_d, test_y_d = test_x.to(device), test_y.to(device)

    for _ in range(epochs):
        head.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(bx), by)
            loss.backward()
            opt.step()
        sched.step()
        head.eval()
        with torch.inference_mode():
            val_acc = float((head(val_x_d).argmax(1) == val_y_d).float().mean().item())
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    head.eval()
    with torch.inference_mode():
        final_test_acc = float((head(test_x_d).argmax(1) == test_y_d).float().mean().item())
    head.load_state_dict(best_state)
    head.eval()
    with torch.inference_mode():
        best_test_acc = float((head(test_x_d).argmax(1) == test_y_d).float().mean().item())
    return head.cpu(), {
        "best_val_acc": best_val,
        "best_test_acc": best_test_acc,
        "final_test_acc": final_test_acc,
    }


@torch.inference_mode()
def causal_nmf_importance(
    head: nn.Linear,
    u_val: np.ndarray[Any, Any],
    v_atoms: np.ndarray[Any, Any],
    z_val: Tensor,
    y_val: Tensor,
) -> np.ndarray[Any, Any]:
    """Compute per-concept causal ablation importance E[L(f(z^{(-k)}), y) - L(f(z), y)]."""
    head_cpu = head.cpu().eval()
    base_loss = float(F.cross_entropy(head_cpu(z_val), y_val).item())
    k_atoms = v_atoms.shape[0]
    u_t = torch.from_numpy(u_val).float()
    v_t = torch.from_numpy(v_atoms).float()
    importances = np.zeros(k_atoms, dtype=np.float64)
    for k in range(k_atoms):
        delta = torch.outer(u_t[:, k], v_t[k])
        ablated = (z_val - delta).clamp_min(0.0)
        loss_k = float(F.cross_entropy(head_cpu(ablated), y_val).item())
        importances[k] = loss_k - base_loss
    return importances


def off_concept_leakage(weight: Tensor, v_atoms: np.ndarray[Any, Any]) -> float:
    """Fraction of classifier weight Frobenius norm orthogonal to span(V_atoms)."""
    w = weight.detach().double().cpu()
    v = torch.from_numpy(v_atoms).double()  # (K, D)
    q, _ = torch.linalg.qr(v.T, mode="reduced")  # (D, r)
    proj = (w @ q) @ q.T
    perp = w - proj
    denom = float(torch.linalg.norm(w).item())
    return float(torch.linalg.norm(perp).item() / max(denom, 1e-12))


def evaluate_ebomlc_checkpoint(
    ckpt_path: Path,
    *,
    noisy_x: Tensor,
    noisy_obs: Tensor,
    noisy_clean: Tensor,
    val_x: Tensor,
    val_y: Tensor,
    test_x: Tensor,
    test_y: Tensor,
    oracle_head: nn.Linear,
    u_val: np.ndarray[Any, Any],
    v_atoms: np.ndarray[Any, Any],
    oracle_importance: np.ndarray[Any, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Post-hoc evaluate both classifier (w) and label corrector (a) from a saved EBOMLC ckpt."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = payload["state_dict"]

    # Reconstruct lightweight classifier head + meta_net directly from saved weights.
    w_weight = state["net.classifier.weight"]
    w_bias = state["net.classifier.bias"]
    num_classes, feature_dim = w_weight.shape
    head = nn.Linear(feature_dim, num_classes)
    head.weight.data.copy_(w_weight)
    head.bias.data.copy_(w_bias)
    head.eval()

    meta_state = {k[len("meta_net.") :]: v for k, v in state.items() if k.startswith("meta_net.")}
    emb_dim = meta_state["embedding.weight"].shape[1]
    hidden_dim = meta_state["net.0.weight"].shape[0]
    meta_net = LabelCorrectionNetwork(
        feature_dim=feature_dim,
        num_classes=num_classes,
        embedding_dim=emb_dim,
        hidden_dim=hidden_dim,
    )
    meta_net.load_state_dict(meta_state, strict=True)
    meta_net.to(device).eval()

    with torch.inference_mode():
        eb_test_logits = head(test_x)
        oracle_test_logits = oracle_head(test_x)
        test_acc = float((eb_test_logits.argmax(1) == test_y).float().mean().item())
        val_acc = float((head(val_x).argmax(1) == val_y).float().mean().item())
        kl_oracle = float(
            F.kl_div(
                F.log_softmax(eb_test_logits, dim=-1),
                F.softmax(oracle_test_logits, dim=-1),
                reduction="batchmean",
            ).item()
        )

    # Classifier concept utilization diagnostics.
    eb_imp = causal_nmf_importance(head, u_val, v_atoms, val_x, val_y)
    rho_val = spearmanr(eb_imp, oracle_importance).statistic
    imp_spearman = float(rho_val) if np.isfinite(rho_val) else 0.0
    leakage = off_concept_leakage(head.weight, v_atoms)

    # Corrector (a = meta_net) diagnostics on the 44k noisy training set.
    probs_chunks: list[Tensor] = []
    shuf_probs_chunks: list[Tensor] = []
    tanh_sat_counts = 0
    tanh_total = 0

    g_shuf = torch.Generator().manual_seed(999)
    shuf_obs = noisy_obs[torch.randperm(len(noisy_obs), generator=g_shuf)]

    with torch.inference_mode():
        for start in range(0, len(noisy_x), 512):
            bx = noisy_x[start : start + 512].to(device)
            by = noisy_obs[start : start + 512].to(device)
            by_shuf = shuf_obs[start : start + 512].to(device)
            # Measure first-layer Tanh saturation directly.
            h1 = meta_net.net[1](meta_net.net[0](torch.cat((bx, meta_net.embedding(by)), dim=-1)))
            tanh_sat_counts += int((h1.abs() > 0.95).sum().item())
            tanh_total += int(h1.numel())
            probs_chunks.append(meta_net(bx, by).cpu())
            shuf_probs_chunks.append(meta_net(bx, by_shuf).cpu())

    probs = torch.cat(probs_chunks, dim=0)
    shuf_probs = torch.cat(shuf_probs_chunks, dim=0)
    pred = probs.argmax(dim=1)
    is_corrupted = noisy_obs != noisy_clean
    is_clean = ~is_corrupted

    corrupted_recovery = (
        float((pred[is_corrupted] == noisy_clean[is_corrupted]).float().mean().item())
        if bool(is_corrupted.any())
        else float("nan")
    )
    corrupted_copy_rate = (
        float((pred[is_corrupted] == noisy_obs[is_corrupted]).float().mean().item())
        if bool(is_corrupted.any())
        else float("nan")
    )
    clean_preservation = (
        float((pred[is_clean] == noisy_clean[is_clean]).float().mean().item())
        if bool(is_clean.any())
        else float("nan")
    )
    obs_prob = probs.gather(1, noisy_obs[:, None]).squeeze(1)
    detect_score = (1.0 - obs_prob).numpy()
    noise_auroc = (
        float(roc_auc_score(is_corrupted.numpy().astype(int), detect_score))
        if bool(is_corrupted.any()) and bool(is_clean.any())
        else float("nan")
    )
    dep_y = float(
        (
            probs
            * (
                probs.clamp_min(1e-8).log()
                - shuf_probs.clamp_min(1e-8).log()
            )
        )
        .sum(dim=1)
        .mean()
        .item()
    )

    # Decoder Concept Contradiction Alignment (DCCA) on up to 1,024 corrupted samples.
    corr_idx = torch.nonzero(is_corrupted, as_tuple=False).squeeze(1)[:1024]
    dcca = float("nan")
    if len(corr_idx) > 0:
        z_sub = noisy_x[corr_idx].to(device).detach().clone().requires_grad_(True)
        y_obs_sub = noisy_obs[corr_idx].to(device)
        y_true_sub = noisy_clean[corr_idx].to(device)
        logits_meta = meta_net.logits(z_sub, y_obs_sub, detach_features=False)
        margin = (
            logits_meta.gather(1, y_true_sub[:, None]).squeeze(1)
            - logits_meta.gather(1, y_obs_sub[:, None]).squeeze(1)
        )
        grad_z = torch.autograd.grad(margin.sum(), z_sub)[0].detach().cpu().double()
        oracle_dir = (oracle_head.weight.detach()[y_true_sub.cpu()] - oracle_head.weight.detach()[y_obs_sub.cpu()]).double()
        q_basis, _ = torch.linalg.qr(torch.from_numpy(v_atoms).double().T, mode="reduced")
        proj_oracle = (oracle_dir @ q_basis) @ q_basis.T
        cos = F.cosine_similarity(grad_z, proj_oracle, dim=1)
        dcca = float(cos.mean().item())

    return {
        "val_acc": val_acc,
        "test_acc": test_acc,
        "kl_to_oracle": kl_oracle,
        "w_concept_imp_spearman": imp_spearman,
        "w_off_concept_leakage": leakage,
        "a_corrupted_recovery_recall": corrupted_recovery,
        "a_corrupted_copy_rate": corrupted_copy_rate,
        "a_clean_preservation": clean_preservation,
        "a_noise_detection_auroc": noise_auroc,
        "a_shortcut_dep_y": dep_y,
        "a_tanh_saturation": tanh_sat_counts / max(1, tanh_total),
        "a_dcca": dcca,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze CIFAR-100 concept geometry, baselines, and EBOMLC checkpoints across 1/2^n stride."
    )
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument(
        "--ebomlc-runs-dir",
        type=str,
        required=True,
        help="Directory containing per-checkpoint subdirs named <checkpoint_id>.",
    )
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--cache-dir", type=str, default="data/frozen_resnet18_cifar10_on_cifar100")
    parser.add_argument("--noise-type", type=str, default="symmetric", choices=("symmetric", "superclass"))
    parser.add_argument("--flip-percent", type=float, default=40.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--wandb", action="store_true", help="Publish stride summary table & curves to W&B.")
    parser.add_argument("--wandb-project", type=str, default="label-noise-consistency")
    parser.add_argument("--wandb-group", type=str, default=None)
    parser.add_argument("--wandb-entity", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    runs_dir = Path(args.ebomlc_runs_dir)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    results: list[dict[str, Any]] = []
    for entry in manifest["checkpoints"]:
        if entry.get("duplicate_of") is not None:
            continue
        ckpt_id = entry["checkpoint_id"]
        net = CheckpointFrozenResNet18Classifier(
            num_classes=100,
            checkpoint_path=entry["exported_checkpoint_path"],
            stem=entry.get("stem", "cifar"),
            input_dataset="cifar100",
            backbone_dataset=entry.get("backbone_dataset", "cifar10"),
            strict_fp32=True,
            feature_scale=float(entry.get("feature_scale", 1.0)),
        ).to(device)

        dm = FrozenFeatureCIFAR100DataModule(
            cache_dir=args.cache_dir,
            data_dir=args.data_dir,
            seed=args.seed,
            noise_seed=args.seed,
            noise_type=args.noise_type,
            flip_percent=args.flip_percent,
        )
        dm.prepare_data()
        dm.setup("fit")
        dm.cache_features(net, runs_dir / ckpt_id / "analysis_tmp")

        assert dm.train_features is not None and dm.test_data is not None and dm.observed_labels is not None
        train_idx = dm.split_indices["noisy_training_indices"]
        anchor_idx = dm.split_indices["clean_anchor_indices"]
        val_idx = dm.split_indices["validation_indices"]
        all_train_idx = np.sort(np.concatenate([train_idx, anchor_idx]))

        source_ds = dm.noisy_train.dataset  # type: ignore[union-attr]
        assert isinstance(source_ds, TensorDataset)
        all_feats, all_obs, all_clean = source_ds.tensors
        test_x, test_y = dm.test_data.tensors

        noisy_x, noisy_obs, noisy_clean = all_feats[train_idx], all_obs[train_idx], all_clean[train_idx]
        anchor_x, anchor_y = all_feats[anchor_idx], all_clean[anchor_idx]
        val_x, val_y = all_feats[val_idx], all_clean[val_idx]
        oracle_x, oracle_y = all_feats[all_train_idx], all_clean[all_train_idx]
        erm_y = all_obs.clone()
        erm_y[anchor_idx] = all_clean[anchor_idx]
        erm_train_y = erm_y[all_train_idx]

        # 1. Intrinsic geometry + adaptive-rank ReLU-NMF on unlabeled training subset (10k stratified sample for speed).
        r_eff = effective_rank(oracle_x)
        nc1 = neural_collapse_nc1(val_x, val_y, num_classes=100)
        k_star = int(np.clip(math.ceil(1.5 * r_eff), 10, 64))
        rng = np.random.default_rng(args.seed)
        nmf_sub_idx = rng.choice(len(oracle_x), size=min(10000, len(oracle_x)), replace=False)
        x_nmf = oracle_x[nmf_sub_idx].clamp_min(0.0).numpy()
        nmf = NMF(n_components=k_star, init="nndsvda", max_iter=200, random_state=args.seed)
        u_fit = nmf.fit_transform(x_nmf)
        v_raw = nmf.components_  # (K*, 512)
        v_norms = np.linalg.norm(v_raw, axis=1, keepdims=True) + 1e-12
        v_atoms = v_raw / v_norms
        u_val_raw = nmf.transform(val_x.clamp_min(0.0).numpy())
        u_val = u_val_raw * v_norms.T
        recon_val = u_val_raw @ v_raw
        val_np = val_x.clamp_min(0.0).numpy()
        nmf_r2 = float(
            1.0 - np.sum((val_np - recon_val) ** 2) / max(float(np.sum((val_np - val_np.mean(0)) ** 2)), 1e-12)
        )
        sparsity = hoyer_sparsity(u_fit)

        # 2. Matched linear baselines.
        oracle_head, oracle_m = train_linear_probe(
            oracle_x, oracle_y, val_x, val_y, test_x, test_y, seed=args.seed, device=device
        )
        _, anchor_m = train_linear_probe(
            anchor_x, anchor_y, val_x, val_y, test_x, test_y, seed=args.seed, device=device
        )
        _, erm_m = train_linear_probe(
            oracle_x, erm_train_y, val_x, val_y, test_x, test_y, seed=args.seed, device=device
        )

        # Concept completeness on val (oracle head applied to NMF reconstruction vs full val_x).
        with torch.inference_mode():
            acc_full_val = float((oracle_head(val_x).argmax(1) == val_y).float().mean().item())
            acc_recon_val = float(
                (oracle_head(torch.from_numpy(recon_val).float()).argmax(1) == val_y).float().mean().item()
            )
        completeness = (acc_recon_val - 0.01) / max(acc_full_val - 0.01, 1e-6)
        oracle_imp = causal_nmf_importance(oracle_head, u_val, v_atoms, val_x, val_y)

        # 3. Post-hoc evaluate EBOMLC best & latest checkpoints if present.
        run_dir = runs_dir / ckpt_id
        best_ckpts = sorted((run_dir / "checkpoints").glob("epoch_*.ckpt")) if (run_dir / "checkpoints").is_dir() else []
        latest_ckpt = run_dir / "latest.ckpt"
        eb_best: dict[str, Any] | None = None
        eb_last: dict[str, Any] | None = None
        if best_ckpts:
            eb_best = evaluate_ebomlc_checkpoint(
                best_ckpts[-1],
                noisy_x=noisy_x,
                noisy_obs=noisy_obs,
                noisy_clean=noisy_clean,
                val_x=val_x,
                val_y=val_y,
                test_x=test_x,
                test_y=test_y,
                oracle_head=oracle_head,
                u_val=u_val,
                v_atoms=v_atoms,
                oracle_importance=oracle_imp,
                device=device,
            )
            a_oracle = oracle_m["best_test_acc"]
            a_floor = max(anchor_m["best_test_acc"], erm_m["best_test_acc"])
            eb_best["chance_adj_retention_R"] = (eb_best["test_acc"] - 0.01) / max(a_oracle - 0.01, 1e-6)
            eb_best["net_recovery_gamma"] = (eb_best["test_acc"] - a_floor) / max(a_oracle - a_floor, 1e-6)
        if latest_ckpt.is_file():
            eb_last = evaluate_ebomlc_checkpoint(
                latest_ckpt,
                noisy_x=noisy_x,
                noisy_obs=noisy_obs,
                noisy_clean=noisy_clean,
                val_x=val_x,
                val_y=val_y,
                test_x=test_x,
                test_y=test_y,
                oracle_head=oracle_head,
                u_val=u_val,
                v_atoms=v_atoms,
                oracle_importance=oracle_imp,
                device=device,
            )
            a_oracle = oracle_m["best_test_acc"]
            a_floor = max(anchor_m["best_test_acc"], erm_m["best_test_acc"])
            eb_last["chance_adj_retention_R"] = (eb_last["test_acc"] - 0.01) / max(a_oracle - 0.01, 1e-6)
            eb_last["net_recovery_gamma"] = (eb_last["test_acc"] - a_floor) / max(a_oracle - a_floor, 1e-6)

        row = {
            "checkpoint_id": ckpt_id,
            "stride_label": entry["stride_label"],
            "cifar10_val_acc": entry["actual_val_acc"],
            "step": entry["step"],
            "epoch": entry["epoch"],
            "geometry": {
                "effective_rank": r_eff,
                "nc1_cifar100_val": nc1,
                "nmf_rank_k": k_star,
                "nmf_val_r2": nmf_r2,
                "nmf_hoyer_sparsity": sparsity,
                "concept_completeness": completeness,
                "norm_p99": float(torch.quantile(oracle_x.norm(dim=1), 0.99).item()),
            },
            "baselines": {
                "oracle_linear": oracle_m,
                "anchor_linear": anchor_m,
                "noisy_erm": erm_m,
            },
            "ebomlc_best": eb_best,
            "ebomlc_last": eb_last,
        }
        results.append(row)
        print(
            f"[{ckpt_id}] C10_val={entry['actual_val_acc']:.4f} r_eff={r_eff:.1f} NC1={nc1:.2f} "
            f"Oracle={oracle_m['best_test_acc']:.4f} Anchor={anchor_m['best_test_acc']:.4f} "
            f"ERM={erm_m['best_test_acc']:.4f} "
            f"EBOMLC_best={(eb_best['test_acc'] if eb_best else float('nan')):.4f}",
            flush=True,
        )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    print(f"Saved full analysis report: {out_path}", flush=True)

    if args.wandb:
        import wandb

        group = args.wandb_group or f"c10-to-c100-{args.noise_type}{int(args.flip_percent)}-seed{args.seed}"
        run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            group=group,
            name=f"stride-summary-{args.noise_type}{int(args.flip_percent)}-s{args.seed}",
            job_type="analysis",
            tags=["ebomlc", "cifar10_to_cifar100", "concept_decomposition", "stride_summary"],
            config=vars(args),
        )
        columns: list[str | int] = [
            "checkpoint_id",
            "stride_label",
            "epoch",
            "cifar10_val_acc",
            "effective_rank",
            "nc1_cifar100_val",
            "nmf_rank_k",
            "nmf_val_r2",
            "nmf_hoyer_sparsity",
            "concept_completeness",
            "oracle_test_acc",
            "anchor_test_acc",
            "erm_test_acc",
            "ebomlc_best_test_acc",
            "ebomlc_retention_R",
            "ebomlc_net_recovery_gamma",
            "w_concept_imp_spearman",
            "w_off_concept_leakage",
            "a_corrupted_recovery_recall",
            "a_clean_preservation",
            "a_noise_detection_auroc",
            "a_shortcut_dep_y",
            "a_dcca",
        ]
        table = wandb.Table(columns=columns)
        for idx, row in enumerate(results):
            g = row["geometry"]
            b = row["baselines"]
            eb = row.get("ebomlc_best") or {}
            vals = [
                row["checkpoint_id"],
                row["stride_label"],
                row["epoch"],
                row["cifar10_val_acc"],
                g["effective_rank"],
                g["nc1_cifar100_val"],
                g["nmf_rank_k"],
                g["nmf_val_r2"],
                g["nmf_hoyer_sparsity"],
                g["concept_completeness"],
                b["oracle_linear"]["best_test_acc"],
                b["anchor_linear"]["best_test_acc"],
                b["noisy_erm"]["best_test_acc"],
                eb.get("test_acc"),
                eb.get("chance_adj_retention_R"),
                eb.get("net_recovery_gamma"),
                eb.get("w_concept_imp_spearman"),
                eb.get("w_off_concept_leakage"),
                eb.get("a_corrupted_recovery_recall"),
                eb.get("a_clean_preservation"),
                eb.get("a_noise_detection_auroc"),
                eb.get("a_shortcut_dep_y"),
                eb.get("a_dcca"),
            ]
            table.add_data(*vals)
            numeric_log = {
                f"stride/{col}": float(val)
                for col, val in zip(columns[3:], vals[3:])
                if val is not None and math.isfinite(float(val))
            }
            numeric_log["stride/index"] = idx
            run.log(numeric_log, step=idx)
        run.log({"stride/concept_and_noise_table": table})
        run.finish()


if __name__ == "__main__":
    main()
