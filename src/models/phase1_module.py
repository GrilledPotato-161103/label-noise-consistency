"""Lightning research code for supervised clustering VAE variants."""

import os
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from lightning import LightningModule
from torch import Tensor, nn

from src.models.components.cluster_vae import (
    CIFARClusterVAE,
    fisher_clustering,
    imq_mmd,
    supervised_contrastive,
)


class Phase1VAELitModule(LightningModule):
    """Fit Gaussian or heavy-tailed VAEs with Fisher or contrastive clustering.

    CIFAR-100 targets are annotations only: no classification or clustering loss
    is computed on them. Evaluation uses deterministic posterior means.
    """

    def __init__(
        self,
        variant: str = "infovae",
        latent_dim: int = 32,
        base_channels: int = 32,
        num_classes: int = 10,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        beta: float = 1.0,
        info_alpha: float = 0.5,
        info_lambda: float = 10.0,
        clustering_weight: float = 5.0,
        classification_weight: float = 10.0,
        warmup_epochs: int = 10,
        clustering_loss: str = "fisher",
        contrastive_temperature: float = 0.1,
        posterior_family: str = "gaussian",
        student_df: float = 8.0,
        kl_samples: int = 4,
    ) -> None:
        """Store the complete objective and architecture in Lightning checkpoints."""
        super().__init__()
        # Required by deterministic CUDA matrix multiplication; set before any
        # device allocations in Lightning's strategy setup.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if variant not in {"infovae", "fisher_vae", "beta_vae"}:
            raise ValueError("variant must be infovae, fisher_vae, or beta_vae.")
        if num_classes != 10:
            raise ValueError("Phase 1 training uses the ten CIFAR-10 classes.")
        if not 0 <= info_alpha <= 1 or info_alpha + info_lambda < 1:
            raise ValueError("InfoVAE requires alpha in [0, 1] and alpha + lambda >= 1.")
        if min(beta, clustering_weight, classification_weight, weight_decay, warmup_epochs) < 0:
            raise ValueError("Loss weights, warmup, and weight_decay must be nonnegative.")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if clustering_loss not in {"fisher", "contrastive"}:
            raise ValueError("clustering_loss must be fisher or contrastive.")
        if contrastive_temperature <= 0 or kl_samples < 1:
            raise ValueError("Positive contrastive temperature and KL sampling count required.")
        self.save_hyperparameters(logger=False)
        self.vae = CIFARClusterVAE(latent_dim, base_channels, posterior_family, student_df)
        self.classifier = nn.Linear(latent_dim, num_classes)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return reconstruction, posterior mean, log variance, and latent sample."""
        return self.vae.forward(images)

    def objective(self, images: Tensor, labels: Tensor) -> dict[str, Tensor]:
        """Compute summed-pixel Gaussian reconstruction and regularized latent losses."""
        reconstruction, mu, logvar, latent = self(images)
        reconstruction_loss = (reconstruction - images).square().flatten(1).sum(1).mean()
        kl = self.vae.latent_kl(mu, logvar, self.hparams["kl_samples"])
        mmd = mu.sum() * 0
        if self.hparams["variant"] == "infovae":
            mmd = imq_mmd(latent, self.vae.sample_prior(latent))
            regularization = (1 - self.hparams["info_alpha"]) * kl
            regularization = (
                regularization
                + (self.hparams["info_alpha"] + self.hparams["info_lambda"] - 1) * mmd
            )
        else:
            regularization = self.hparams["beta"] * kl
        clustering = (
            supervised_contrastive(mu, labels, self.hparams["contrastive_temperature"])
            if self.hparams["clustering_loss"] == "contrastive"
            else fisher_clustering(mu, labels)
        )
        classification = F.cross_entropy(self.classifier(mu), labels)
        warmup = min(1.0, (self.current_epoch + 1) / max(self.hparams["warmup_epochs"], 1))
        loss = reconstruction_loss + warmup * regularization
        loss = loss + self.hparams["clustering_weight"] * clustering
        loss = loss + self.hparams["classification_weight"] * classification
        return {
            "loss": loss,
            "reconstruction": reconstruction_loss,
            "kl": kl,
            "mmd": mmd,
            "clustering": clustering,
            "classification": classification,
        }

    def training_step(self, batch: Mapping[str, Tensor], batch_idx: int) -> Tensor:
        """Optimize the VAE using only CIFAR-10 training images and labels."""
        losses = self.objective(batch["image"], batch["label"])
        self.log_dict(
            {f"train/{key}": value for key, value in losses.items()},
            on_step=False,
            on_epoch=True,
            batch_size=len(batch["image"]),
        )
        return losses["loss"]

    def latent_batch(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """Produce detached annotations without interpreting a CIFAR-100 label as CIFAR-10."""
        images = batch["image"]
        reconstruction, mu, logvar, _ = self(images)
        return {
            "mu": mu.detach().float(),
            "logvar": logvar.detach().float(),
            "label": batch["label"],
            "original_label": batch["original_label"],
            "sample_index": batch["sample_index"],
            "predicted_cifar10_label": self.classifier(mu).argmax(1),
            "reconstruction_mse": (images - reconstruction).square().flatten(1).mean(1),
        }

    def validation_step(self, batch: Mapping[str, Tensor], batch_idx: int) -> dict[str, Tensor]:
        """Report reconstruction only; class labels are used by the diagnostic callback."""
        outputs = self.latent_batch(batch)
        self.log(
            "val/reconstruction",
            outputs["reconstruction_mse"].mean(),
            batch_size=len(batch["image"]),
        )
        return outputs

    def test_step(
        self, batch: Mapping[str, Tensor], batch_idx: int, dataloader_idx: int = 0
    ) -> dict[str, Tensor]:
        """Evaluate both domains with reconstruction, never a cross-domain class loss."""
        outputs = self.latent_batch(batch)
        domain = ("cifar10_test", "cifar100_test")[dataloader_idx]
        self.log(
            f"test/{domain}/reconstruction",
            outputs["reconstruction_mse"].mean(),
            batch_size=len(batch["image"]),
            add_dataloader_idx=False,
        )
        return outputs

    def configure_optimizers(self) -> Any:
        """Use AdamW for both the generative model and label-supervision head."""
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams["learning_rate"],
            weight_decay=self.hparams["weight_decay"],
        )
