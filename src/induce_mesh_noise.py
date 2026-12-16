"""Induce noisy CIFAR-10 labels from a frozen contrastive VAE and cached inflated-KDE memberships."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from src.data.components.label_noise.mesh import (
    SelectionMode,
    fit_inflated_mesh,
    labels_from_likelihoods,
    load_membership_cache,
    membership_cache_key,
    resolve_flip_rate,
    save_membership_cache,
)
from src.data.datamodule.phase1 import AnnotatedCIFARDataset
from src.models.phase1_module import Phase1VAELitModule

Cloud = dict[str, NDArray[Any]]


@torch.inference_mode()
def encode_contrastive_training(
    checkpoint: Path,
    data_dir: Path,
    batch_size: int = 256,
    device: str = "auto",
    num_workers: int = 0,
) -> tuple[Cloud, dict[str, Any]]:
    """Encode only the official training split, preserving its native sample order."""
    if batch_size < 1 or num_workers < 0:
        raise ValueError("Positive batch size and nonnegative worker count required.")
    selected_device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    if selected_device not in {"cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, or cuda.")
    model = Phase1VAELitModule.load_from_checkpoint(checkpoint, map_location="cpu")
    if model.hparams["clustering_loss"] != "contrastive":
        raise ValueError("Use a checkpoint trained with contrastive clustering.")
    model.eval().requires_grad_(False).to(selected_device)
    raw = CIFAR10(str(data_dir), train=True, download=False)
    dataset = AnnotatedCIFARDataset(raw, range(len(raw)), range(10))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=selected_device == "cuda",
    )
    batches: dict[str, list[NDArray[Any]]] = {
        key: [] for key in ("mu", "logvar", "label", "original_label", "sample_index")
    }
    for batch in loader:
        mu, logvar = model.vae.encode(batch["image"].to(selected_device))
        batches["mu"].append(mu.cpu().numpy())
        batches["logvar"].append(logvar.cpu().numpy())
        for key in ("label", "original_label", "sample_index"):
            batches[key].append(batch[key].numpy())
    cloud = {key: np.concatenate(parts) for key, parts in batches.items()}
    cloud["class_name"] = np.asarray(raw.classes)[cloud["label"]]
    cloud["domain"] = np.full(len(raw), "cifar10_train")
    with checkpoint.open("rb") as stream:
        checkpoint_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = {
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_digest,
        "model_hyperparameters": dict(model.hparams),
        "device": selected_device,
        "class_names": raw.classes,
        "samples": len(raw),
        "latent_dimensions": cloud["mu"].shape[1],
        "statistics_split": "official cifar10_train",
        "test_split_used": False,
        "latent_representation": "deterministic posterior means; no retraining or sampling",
    }
    return cloud, metadata


def compute_or_load_membership_cache(
    *,
    checkpoint: Path | None = None,
    membership_cache: Path | None = None,
    membership_cache_dir: Path | None = None,
    data_dir: Path = Path("data"),
    mesh_scale: float = 1.5,
    temperature: float = 1.0,
    bandwidth_factor: float = 1.0,
    shrinkage: float = 0.05,
    ridge: float = 1e-4,
    batch_size: int = 256,
    device: str = "auto",
    num_workers: int = 0,
    chunk_size: int = 512,
) -> tuple[dict[str, NDArray[Any]], dict[str, Any], Any | None]:
    """Load cached KDE class-distribution memberships or compute and cache them once."""
    if membership_cache is not None:
        raw = CIFAR10(str(data_dir), train=True, download=False)
        expected = np.asarray(raw.targets, dtype=np.int64)
        cached, meta = load_membership_cache(
            membership_cache, expected_clean_labels=expected, temperature=temperature
        )
        meta.setdefault("class_names", list(raw.classes))
        meta.setdefault("statistics_split", "official cifar10_train")
        meta.setdefault("test_split_used", False)
        meta["membership_cache_reused"] = True
        return cached, meta, None

    if checkpoint is None:
        raise ValueError("Provide either checkpoint or membership_cache.")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not np.isfinite(mesh_scale) or mesh_scale < 1:
        raise ValueError("mesh_scale must be finite and at least one.")
    if not np.isfinite(bandwidth_factor) or bandwidth_factor <= 0 or chunk_size < 1:
        raise ValueError("Positive finite bandwidth_factor and positive chunk_size required.")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive.")

    with checkpoint.open("rb") as stream:
        checkpoint_digest = hashlib.file_digest(stream, "sha256").hexdigest()

    cache_path: Path | None = None
    expected_labels: NDArray[Any] | None = None
    identity: dict[str, Any] = {}
    if membership_cache_dir is not None:
        raw = CIFAR10(str(data_dir), train=True, download=False)
        expected_labels = np.asarray(raw.targets, dtype=np.int64)
        identity = {
            "schema_version": 1,
            "checkpoint_sha256": checkpoint_digest,
            "samples": len(expected_labels),
            "mesh_scale": float(mesh_scale),
            "bandwidth_factor": float(bandwidth_factor),
            "shrinkage": float(shrinkage),
            "ridge": float(ridge),
            "statistics_split": "official cifar10_train",
        }
        key = membership_cache_key(identity)
        cache_path = Path(membership_cache_dir) / f"kde_membership_{key}.npz"
        if cache_path.is_file():
            cached, meta = load_membership_cache(
                cache_path, expected_clean_labels=expected_labels, temperature=temperature
            )
            meta.setdefault("class_names", list(raw.classes))
            meta.setdefault("checkpoint", str(checkpoint.resolve()))
            meta.setdefault("checkpoint_sha256", checkpoint_digest)
            meta.setdefault("statistics_split", "official cifar10_train")
            meta.setdefault("test_split_used", False)
            meta["membership_cache_reused"] = True
            return cached, meta, None

    print(
        "Encoding official CIFAR-10 training images with frozen contrastive weights...", flush=True
    )
    cloud, report = encode_contrastive_training(
        checkpoint, data_dir, batch_size, device, num_workers
    )
    distribution = fit_inflated_mesh(
        cloud["mu"], cloud["label"], mesh_scale, bandwidth_factor, shrinkage, ridge
    )
    print(f"Scoring all {len(cloud['mu'])} points against inflated class KDEs...", flush=True)
    likelihood = distribution.log_likelihood(cloud["mu"], chunk_size)

    extra: dict[str, NDArray[Any]] = {
        str(key): cloud[key]
        for key in ("mu", "logvar", "label", "original_label", "class_name", "domain")
        if key in cloud
    }
    if cache_path is not None:
        cache_meta = save_membership_cache(
            cache_path,
            cloud["sample_index"],
            cloud["label"],
            likelihood,
            temperature=temperature,
            metadata={**report, "identity": identity},
            extra_arrays=extra,
        )
        cached, _ = load_membership_cache(
            cache_path, expected_clean_labels=expected_labels, temperature=temperature
        )
        report.update(
            {
                "membership_cache_path": cache_meta["cache_path"],
                "membership_cache_sha256": cache_meta["cache_sha256"],
                "membership_cache_reused": False,
            }
        )
        for key in ("label", "original_label", "class_name", "domain"):
            if key in cloud:
                cached[key] = cloud[key]
        return cached, report, distribution

    data: dict[str, NDArray[Any]] = {
        **cloud,
        "clean_labels": cloud["label"].astype(np.int64, copy=True),
        "class_log_likelihood": likelihood,
    }
    report["membership_cache_reused"] = False
    return data, report, distribution


def generate_mesh_noise(
    checkpoint: Path | None,
    output_dir: Path,
    data_dir: Path = Path("data"),
    mesh_scale: float = 1.5,
    noise_rate: float | None = 0.7,
    flip_percent: float | None = None,
    selection_mode: SelectionMode = "random",
    temperature: float = 1.0,
    bandwidth_factor: float = 1.0,
    seed: int = 42,
    batch_size: int = 256,
    device: str = "auto",
    num_workers: int = 0,
    chunk_size: int = 512,
    membership_cache: Path | None = None,
    membership_cache_dir: Path | None = None,
) -> Path:
    """Run (or reuse cached) KDE class-distribution scoring and flip labels by mode/budget."""
    if output_dir.exists():
        raise FileExistsError(output_dir)
    if selection_mode not in ("random", "entropy_rank"):
        raise ValueError("selection_mode must be 'random' or 'entropy_rank'.")
    resolved_rate = resolve_flip_rate(
        noise_rate=None if (flip_percent is not None and noise_rate == 0.7) else noise_rate,
        flip_percent=flip_percent,
        default=0.7,
    )
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive.")

    cached, report, distribution = compute_or_load_membership_cache(
        checkpoint=checkpoint,
        membership_cache=membership_cache,
        membership_cache_dir=membership_cache_dir,
        data_dir=data_dir,
        mesh_scale=mesh_scale,
        temperature=temperature,
        bandwidth_factor=bandwidth_factor,
        batch_size=batch_size,
        device=device,
        num_workers=num_workers,
        chunk_size=chunk_size,
    )

    output_dir.mkdir(parents=True, exist_ok=False)
    if "mu" in cached and "logvar" in cached:
        latent_keys = [
            key
            for key in ("mu", "logvar", "label", "original_label", "sample_index", "class_name", "domain")
            if key in cached
        ]
        np.savez_compressed(
            output_dir / "training_latents.npz",
            **cast(dict[str, Any], {key: cached[key] for key in latent_keys}),
        )
    if distribution is not None:
        np.savez_compressed(
            output_dir / "inflated_distributions.npz",
            support=distribution.support,
            labels=distribution.labels,
            centers=distribution.centers,
            kernel_covariance=distribution.kernel_covariance,
            counts=distribution.counts,
            mesh_scale=mesh_scale,
        )

    selection_desc = (
        "uniform without replacement, exact rounded global flip budget"
        if selection_mode == "random"
        else "top-ranked descending KDE membership entropy (log-space tie-break), exact rounded global flip budget"
    )
    report.update(
        {
            "complete": False,
            "mesh_scale": mesh_scale,
            "noise_rate_requested": resolved_rate,
            "flip_percent_requested": resolved_rate * 100.0,
            "selection_mode": selection_mode,
            "temperature": temperature,
            "bandwidth_factor": bandwidth_factor,
            "shrinkage": 0.05,
            "ridge": 1e-4,
            "seed": seed,
            "batch_size": batch_size,
            "chunk_size": chunk_size,
            "geometry": "implicit full-dimensional convex hull of every scaled class point",
            "inflation": "support = center + mesh_scale * (mu - center)",
            "density": "equal-component Gaussian KDE on inflated support; Scott bandwidth",
            "kernel_scaling": "kernel covariance multiplied by mesh_scale**2",
            "density_support": "Gaussian kernels have full support, including outside the hull",
            "class_priors": "uniform",
            "selection": selection_desc,
            "replacement": "preassigned likelihood weights conditioned on a different clean class",
            "versions": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
            },
        }
    )
    manifest = output_dir / "manifest.json"
    manifest.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    result = labels_from_likelihoods(
        cached["class_log_likelihood"],
        cached["clean_labels"],
        noise_rate=resolved_rate,
        temperature=temperature,
        seed=seed,
        selection_mode=selection_mode,
    )
    combined = {**cached, **result}
    np.savez_compressed(output_dir / "noisy_labels.npz", **cast(dict[str, Any], combined))

    class_names = list(report["class_names"])
    with (output_dir / "labels.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "sample_index",
                "clean_label",
                "noisy_label",
                "corrupted",
                "membership_entropy",
                "membership_entropy_normalized",
                "entropy_rank",
                *[f"soft_{name}" for name in class_names],
                *[f"flip_weight_{name}" for name in class_names],
            ]
        )
        for row in range(len(result["clean_labels"])):
            writer.writerow(
                [
                    int(cached["sample_index"][row]),
                    int(result["clean_labels"][row]),
                    int(result["noisy_labels"][row]),
                    int(result["corrupted"][row]),
                    float(result["membership_entropy"][row]),
                    float(result["membership_entropy_normalized"][row]),
                    int(result["entropy_rank"][row]),
                    *result["soft_labels"][row],
                    *result["destination_probabilities"][row],
                ]
            )
    probabilities = result["soft_labels"]
    corrupted = result["corrupted"]
    report.update(
        {
            "complete": True,
            "flipped_samples": int(corrupted.sum()),
            "noise_rate_realized": float(corrupted.mean()),
            "flip_percent_realized": float(corrupted.mean() * 100.0),
            "transition_counts": result["transition_counts"].tolist(),
            "mean_soft_clean_probability": float(
                probabilities[np.arange(len(probabilities)), result["clean_labels"]].mean()
            ),
            "mean_soft_entropy_nats": float(result["membership_entropy"].mean()),
            "mean_flipped_entropy_nats": float(result["membership_entropy"][corrupted].mean())
            if corrupted.any()
            else 0.0,
            "mean_unflipped_entropy_nats": float(result["membership_entropy"][~corrupted].mean())
            if (~corrupted).any()
            else 0.0,
        }
    )
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (output_dir / "requirements-freeze.txt").write_text(freeze, encoding="utf-8")
    manifest.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"Saved {report['flipped_samples']} flips ({selection_mode}, {report['flip_percent_realized']:.2f}%) to {output_dir}",
        flush=True,
    )
    return output_dir


def main() -> None:
    """Parse checkpoint/cache and induction parameters without training or downloading data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--membership-cache",
        type=Path,
        default=None,
        help="Existing KDE membership cache (.npz) or noisy_labels.npz to reuse directly.",
    )
    parser.add_argument(
        "--membership-cache-dir",
        type=Path,
        default=Path("data/kde_membership_cache"),
        help="Directory to cache computed per-sample class-distribution KDE memberships.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--mesh-scale", type=float, default=1.5)
    parser.add_argument(
        "--noise-rate",
        type=float,
        default=None,
        help="Fraction of samples to flip in [0, 1] (default 0.7 if --flip-percent not set).",
    )
    parser.add_argument(
        "--flip-percent",
        type=float,
        default=None,
        help="Percentage of samples to flip in [0, 100] (alternative to --noise-rate).",
    )
    parser.add_argument(
        "--selection-mode",
        choices=("random", "entropy_rank"),
        default="random",
        help="How flipped samples are selected: uniform random or top membership-entropy rank.",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--bandwidth-factor", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=512)
    args = vars(parser.parse_args())
    if args["checkpoint"] is None and args["membership_cache"] is None:
        parser.error("Provide --checkpoint or --membership-cache.")
    if args["output_dir"] is None:
        timestamp = datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d_%H-%M-%S")
        args["output_dir"] = Path("outputs") / f"phase_2_mesh_{timestamp}"
    generate_mesh_noise(**args)


if __name__ == "__main__":
    main()
