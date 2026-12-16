"""Lightning callbacks exporting annotated latent clouds and class diagnostics."""

import csv
import json
import platform
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from lightning import Callback, LightningModule, Trainer
from numpy.typing import NDArray
from torch import Tensor

from src.data.datamodule.phase1 import Phase1CIFARDataModule
from src.models.phase1_module import Phase1VAELitModule
from src.utils.latent_statistics import classwise_statistics

Cloud = dict[str, NDArray[Any]]


class LatentAnalysisCallback(Callback):
    """Separate latent analysis from the LitModule's training objective.

    Validation emits classwise distributions at a configurable cadence, without
    test-based checkpoint selection. Testing exports held-out domains and can
    export training embeddings using exactly the same checkpoint. DDP is rejected
    instead of silently exporting incomplete per-rank clouds.
    """

    def __init__(
        self,
        output_dir: str | Path,
        every_n_epochs: int = 10,
        shrinkage: float = 0.05,
        ridge: float = 1e-4,
        tsne_max_points: int | None = 10_000,
        tsne_perplexity: float = 30.0,
        tsne_max_iter: int = 1000,
        seed: int = 42,
        tsne_n_components: int = 3,
        export_train_latents: bool = True,
    ) -> None:
        """Configure reproducible, bounded projection costs and covariance estimates."""
        super().__init__()
        if every_n_epochs < 1 or (tsne_max_points is not None and tsne_max_points < 2):
            raise ValueError(
                "Positive analysis cadence and at least two projection points required."
            )
        if not 0 <= shrinkage <= 1 or ridge <= 0 or tsne_perplexity <= 0 or tsne_max_iter < 250:
            raise ValueError("Invalid covariance regularization or t-SNE settings.")
        if tsne_n_components not in (2, 3):
            raise ValueError("tsne_n_components must be 2 or 3.")
        self.output_dir = Path(output_dir)
        self.every_n_epochs = every_n_epochs
        self.shrinkage = shrinkage
        self.ridge = ridge
        self.tsne_max_points = tsne_max_points
        self.tsne_perplexity = tsne_perplexity
        self.tsne_max_iter = tsne_max_iter
        self.seed = seed
        self.tsne_n_components = tsne_n_components
        self.export_train_latents = export_train_latents
        self.validation_batches: list[dict[str, Tensor]] = []
        self.test_batches: dict[int, list[dict[str, Tensor]]] = {}

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        """Fail before training if artifact export cannot preserve all samples."""
        if trainer.world_size != 1:
            raise RuntimeError("LatentAnalysisCallback currently requires a single device.")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _detach(outputs: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """Release GPU references promptly while collecting complete output batches."""
        return {key: value.detach().cpu() for key, value in outputs.items()}

    @staticmethod
    def _cloud(batches: list[dict[str, Tensor]]) -> Cloud:
        """Concatenate and sort by original split index, independent of batch size."""
        if not batches:
            raise ValueError("No latent batches were produced; check the trainer's batch limits.")
        cloud = {key: torch.cat([batch[key] for batch in batches]).numpy() for key in batches[0]}
        order = np.argsort(cloud["sample_index"])
        return {key: value[order] for key, value in cloud.items()}

    def _statistics(self, cloud: Cloud, names: list[str]) -> Cloud:
        """Use total aggregate-posterior covariance for Fisher separation."""
        return classwise_statistics(
            cloud["mu"], cloud["logvar"], cloud["label"], len(names), self.shrinkage, self.ridge
        )

    def _write_statistics(self, directory: Path, cloud: Cloud, names: list[str]) -> Cloud:
        """Save machine-readable moments plus human-readable pairwise matrices."""
        directory.mkdir(parents=True, exist_ok=True)
        stats = self._statistics(cloud, names)
        np.savez_compressed(
            directory / "class_distributions.npz",
            **cast(dict[str, Any], stats),
            class_names=np.asarray(names),
        )
        report = {
            "class_names": names,
            "counts": stats["counts"].tolist(),
            "missing_classes": [
                name for name, present in zip(names, stats["present"]) if not present
            ],
            "covariance": "Cov(mu|y) + E[diag(exp(logvar))|y]; population moments; isotropic shrinkage + ridge",
            "shrinkage": self.shrinkage,
            "ridge": self.ridge,
            "fisher_definition": "D_ij=(m_i-m_j)^T ((S_i+S_j)/2)^-1 (m_i-m_j); regularized Fisher discriminant separation, not Fisher-Rao geodesic distance",
            "impurity_definition": "1/(1+D_ij); heuristic similarity, not a measured label error probability; self similarity=1",
            "fisher": stats["fisher"].tolist(),
            "impurity": stats["impurity"].tolist(),
            "valid_pairs": stats["valid_pairs"].tolist(),
        }
        (directory / "statistics.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        for key in ("fisher", "impurity"):
            with (directory / f"pairwise_{key}.csv").open(
                "w", newline="", encoding="utf-8"
            ) as stream:
                writer = csv.writer(stream)
                writer.writerow(["class", *names])
                writer.writerows([name, *row] for name, row in zip(names, stats[key]))
        return stats

    def on_validation_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Discard previous epoch outputs, including sanity-check outputs."""
        self.validation_batches = []

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Collect outputs only at requested analysis epochs."""
        if not trainer.sanity_checking and (trainer.current_epoch + 1) % self.every_n_epochs == 0:
            self.validation_batches.append(self._detach(outputs))

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Persist labelwise test distributions without adding them to the objective."""
        if not self.validation_batches:
            return
        dm = cast(Phase1CIFARDataModule, cast(Any, trainer).datamodule)
        metadata = dm.artifact_metadata()
        cloud = self._cloud(self.validation_batches)
        path = self.output_dir / "validation" / f"epoch_{trainer.current_epoch:04d}"
        stats = self._write_statistics(path, cloud, metadata["cifar10_test"]["class_names"])
        valid = stats["valid_pairs"] & ~np.eye(len(stats["counts"]), dtype=bool)
        if valid.any():
            pl_module.log("val/fisher_mean", float(stats["fisher"][valid].mean()), on_epoch=True)
            pl_module.log(
                "val/impurity_mean", float(stats["impurity"][valid].mean()), on_epoch=True
            )
        self.validation_batches = []

    def on_test_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Reset per-domain buffers before a fresh checkpoint evaluation."""
        self.test_batches = {}

    def on_test_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Retain each domain's native class annotations independently."""
        self.test_batches.setdefault(dataloader_idx, []).append(self._detach(outputs))

    def _write_cloud(
        self, domain: str, cloud: Cloud, names: list[str], original_names: list[str]
    ) -> None:
        """Write every latent and sample annotation, including posterior uncertainty."""
        directory = self.output_dir / "latents" / domain
        directory.mkdir(parents=True, exist_ok=True)
        cloud["class_name"] = np.asarray(names)[cloud["label"]]
        cloud["original_class_name"] = np.asarray(original_names)[cloud["original_label"]]
        cloud["domain"] = np.full(len(cloud["label"]), domain)
        np.savez_compressed(directory / "point_cloud.npz", **cast(dict[str, Any], cloud))
        dim = cloud["mu"].shape[1]
        with (directory / "point_cloud.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            annotations = [
                "domain",
                "sample_index",
                "label",
                "original_label",
                "class_name",
                "original_class_name",
                "predicted_cifar10_label",
                "reconstruction_mse",
            ]
            writer.writerow(
                [
                    *annotations,
                    *[f"mu_{i}" for i in range(dim)],
                    *[f"logvar_{i}" for i in range(dim)],
                ]
            )
            for index in range(len(cloud["label"])):
                writer.writerow(
                    [
                        *[cloud[key][index] for key in annotations],
                        *cloud["mu"][index],
                        *cloud["logvar"][index],
                    ]
                )
        self._write_statistics(directory, cloud, names)

    def _projection(self, clouds: dict[str, Cloud], stem: str) -> None:
        """Project a stratified latent subset with t-SNE and save arrays, CSV, and static PNG."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE

        points = np.concatenate([cloud["mu"] for cloud in clouds.values()])
        annotations = {
            key: np.concatenate([cloud[key] for cloud in clouds.values()])
            for key in (
                "sample_index",
                "label",
                "original_label",
                "class_name",
                "original_class_name",
                "domain",
            )
        }
        if len(points) < 2:
            raise ValueError("At least two samples are required for t-SNE.")

        # Deterministically subsample in round-robin order over (domain, class) strata
        # so large in-distribution domains cannot crowd out smaller evaluation domains.
        rng = np.random.default_rng(self.seed)
        indices = np.arange(len(points))
        if self.tsne_max_points is not None and len(points) > self.tsne_max_points:
            strata = np.char.add(
                np.char.add(annotations["domain"], "/"), annotations["class_name"]
            )
            groups = [rng.permutation(np.flatnonzero(strata == s)) for s in np.unique(strata)]
            selected: list[int] = []
            for offset in range(max(map(len, groups))):
                for group in groups:
                    if offset < len(group) and len(selected) < self.tsne_max_points:
                        selected.append(int(group[offset]))
            indices = np.asarray(selected, dtype=np.int64)

        subset = points[indices].astype(np.float64)
        if subset.shape[1] > 50 and len(subset) > 50:
            subset = PCA(n_components=50, random_state=self.seed).fit_transform(subset)
        perplexity = min(self.tsne_perplexity, max(1.0, (len(subset) - 1) / 3.0))
        embedding = TSNE(
            n_components=self.tsne_n_components,
            perplexity=perplexity,
            max_iter=self.tsne_max_iter,
            init="pca" if len(subset) > self.tsne_n_components else "random",
            learning_rate="auto",
            random_state=self.seed,
        ).fit_transform(subset)

        viz_dir = self.output_dir / "visualizations"
        viz_dir.mkdir(parents=True, exist_ok=True)
        ann = {key: value[indices] for key, value in annotations.items()}
        payload: dict[str, Any] = {"embedding": embedding, "xy": embedding[:, :2], **ann}
        if self.tsne_n_components == 3:
            payload["xyz"] = embedding
        np.savez_compressed(viz_dir / f"{stem}_tsne.npz", **payload)

        coord_names = ["x", "y", "z"][: self.tsne_n_components]
        with (viz_dir / f"{stem}_tsne.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    *coord_names,
                    "sample_index",
                    "label",
                    "original_label",
                    "class_name",
                    "original_class_name",
                    "domain",
                ]
            )
            for row in range(len(embedding)):
                writer.writerow(
                    [
                        *embedding[row].tolist(),
                        int(ann["sample_index"][row]),
                        int(ann["label"][row]),
                        int(ann["original_label"][row]),
                        str(ann["class_name"][row]),
                        str(ann["original_class_name"][row]),
                        str(ann["domain"][row]),
                    ]
                )

        (viz_dir / f"{stem}_tsne.json").write_text(
            json.dumps(
                {
                    "samples": len(embedding),
                    "n_components": self.tsne_n_components,
                    "perplexity": float(perplexity),
                    "max_iter": self.tsne_max_iter,
                    "seed": self.seed,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Render a static 2D or 3D matplotlib scatter for quick inspection without JS viewers.
        fig = plt.figure(figsize=(8, 6.5))
        if self.tsne_n_components == 3:
            ax = fig.add_subplot(111, projection="3d")
            ax.scatter(
                embedding[:, 0],
                embedding[:, 1],
                embedding[:, 2],
                c=ann["label"],
                cmap="tab10",
                s=6,
                alpha=0.75,
            )
        else:
            ax = fig.add_subplot(111)
            ax.scatter(
                embedding[:, 0],
                embedding[:, 1],
                c=ann["label"],
                cmap="tab10",
                s=6,
                alpha=0.75,
            )
        ax.set_title(f"{stem} t-SNE (n={len(embedding)})")
        fig.savefig(viz_dir / f"{stem}_tsne.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

    @torch.inference_mode()
    def on_test_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Export test clouds, optional training cloud, weights, and annotated projections."""
        module = cast(Phase1VAELitModule, pl_module)
        dm = cast(Phase1CIFARDataModule, cast(Any, trainer).datamodule)
        metadata = dm.artifact_metadata()
        test_domains = [
            domain for domain in ("cifar10_test", "cifar100_test") if domain in metadata
        ]
        clouds: dict[str, Cloud] = {
            domain: self._cloud(self.test_batches[index])
            for index, domain in enumerate(test_domains)
        }
        was_training = module.training
        module.eval()
        try:
            batches = []
            if self.export_train_latents:
                for batch in dm.latent_train_dataloader():
                    device_batch = {key: value.to(module.device) for key, value in batch.items()}
                    batches.append(self._detach(module.latent_batch(device_batch)))
                clouds["cifar10_train"] = self._cloud(batches)
        finally:
            module.train(was_training)
        for domain, cloud in clouds.items():
            self._write_cloud(
                domain,
                cloud,
                metadata[domain]["class_names"],
                metadata[domain].get("original_class_names", metadata[domain]["class_names"]),
            )
            metadata[domain]["exported_size"] = len(cloud["label"])
            metadata[domain]["complete"] = len(cloud["label"]) == metadata[domain]["size"]
        weights = self.output_dir / "weights"
        weights.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": {
                    key: value.detach().cpu() for key, value in module.state_dict().items()
                },
                "hyper_parameters": dict(module.hparams),
            },
            weights / "model.pt",
        )
        trainer.save_checkpoint(weights / "evaluated.ckpt")
        metadata["evaluated_checkpoint"] = str(trainer.ckpt_path or "current weights")
        metadata["model_hyperparameters"] = dict(module.hparams)
        metadata["analysis"] = {
            "tsne_n_components": self.tsne_n_components,
            "export_train_latents": self.export_train_latents,
        }
        metadata["versions"] = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        }
        freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        (self.output_dir / "requirements-freeze.txt").write_text(freeze, encoding="utf-8")
        try:
            metadata["git_commit"] = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
            ).strip()
            metadata["git_dirty"] = bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
                ).strip()
            )
        except (OSError, subprocess.CalledProcessError):
            metadata["git_commit"] = "unavailable"
        (self.output_dir / "manifest.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
        )
        self._projection({domain: clouds[domain] for domain in test_domains}, "test_joint")
        if self.export_train_latents:
            self._projection({"cifar10_train": clouds["cifar10_train"]}, "cifar10_train")
        self.test_batches = {}
