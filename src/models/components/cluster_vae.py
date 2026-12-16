"""Convolutional VAE and label-based clustering objectives for CIFAR images."""

import math
from itertools import pairwise
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class CIFARClusterVAE(nn.Module):
    """Encode RGB 32x32 images without conditioning the encoder on their labels."""

    def __init__(
        self,
        latent_dim: int = 32,
        base_channels: int = 32,
        posterior_family: str = "gaussian",
        student_df: float = 8.0,
    ) -> None:
        """Build a finite-variance latent encoder and an image-mean decoder."""
        super().__init__()
        if latent_dim < 2 or base_channels < 4 or base_channels % 4:
            raise ValueError(
                "latent_dim >= 2 and base_channels a positive multiple of 4 required."
            )
        self.latent_dim = latent_dim
        self.base_channels = base_channels
        if posterior_family not in {"gaussian", "student_t"}:
            raise ValueError("posterior_family must be gaussian or student_t.")
        if not math.isfinite(student_df) or student_df <= 2:
            raise ValueError("student_df must be finite and greater than two for finite variance.")
        self.posterior_family = posterior_family
        self.student_df = student_df
        channels = (3, base_channels, base_channels * 2, base_channels * 4)
        layers: list[nn.Module] = []
        for source, target in pairwise(channels):
            layers.extend([nn.Conv2d(source, target, 4, 2, 1), nn.GroupNorm(4, target), nn.SiLU()])
        self.encoder = nn.Sequential(*layers, nn.Flatten())
        self.feature_dim = channels[-1] * 4 * 4
        self.mu = nn.Linear(self.feature_dim, latent_dim)
        self.logvar = nn.Linear(self.feature_dim, latent_dim)
        self.decoder_input = nn.Linear(latent_dim, self.feature_dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(channels[-1], channels[-2], 4, 2, 1),
            nn.GroupNorm(4, channels[-2]),
            nn.SiLU(),
            nn.ConvTranspose2d(channels[-2], channels[-3], 4, 2, 1),
            nn.GroupNorm(4, channels[-3]),
            nn.SiLU(),
            nn.ConvTranspose2d(channels[-3], 3, 4, 2, 1),
            nn.Sigmoid(),
        )

    def encode(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """Return posterior mean and bounded log variance."""
        features = self.encoder(images)
        return self.mu(features), self.logvar(features).clamp(-12.0, 8.0)

    def decode(self, latent: Tensor) -> Tensor:
        """Decode latent vectors to RGB means in [0, 1]."""
        features = self.decoder_input(latent).reshape(-1, self.base_channels * 4, 4, 4)
        return self.decoder(features)  # type: ignore[no-any-return]

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Sample during training and use posterior means during evaluation."""
        mu, logvar = self.encode(images)
        if not self.training:
            latent = mu
        elif self.posterior_family == "gaussian":
            latent = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        else:
            latent = self.student_posterior(mu, logvar).rsample()
        return self.decode(latent), mu, logvar, latent

    def student_posterior(self, mu: Tensor, logvar: Tensor) -> torch.distributions.StudentT:
        """Return independent t marginals whose actual variance is exp(logvar)."""
        scale = (0.5 * logvar.float()).exp() * math.sqrt((self.student_df - 2) / self.student_df)
        return torch.distributions.StudentT(self.student_df, loc=mu.float(), scale=scale)

    def sample_prior(self, reference: Tensor) -> Tensor:
        """Sample a matched unit-variance Gaussian or heavy-tailed t prior."""
        if self.posterior_family == "gaussian":
            return torch.randn_like(reference)
        return self.student_posterior(
            torch.zeros_like(reference), torch.zeros_like(reference)
        ).rsample()

    def latent_kl(self, mu: Tensor, logvar: Tensor, samples: int = 4) -> Tensor:
        """Analytic Gaussian KL or a differentiable entropy-based MC t-to-t KL.

        Finite Monte Carlo estimates may be negative and are not clipped. t scale
        is normalized so logvar always denotes the actual finite variance.
        """
        if self.posterior_family == "gaussian":
            return (
                -0.5
                * (1 + logvar.float() - mu.float().square() - logvar.float().exp()).sum(1).mean()
            )
        if samples < 1:
            raise ValueError("KL sampling count must be positive.")
        posterior = self.student_posterior(mu, logvar)
        prior = self.student_posterior(torch.zeros_like(mu), torch.zeros_like(logvar))
        draws = posterior.rsample((samples,))
        entropy = cast(Tensor, cast(Any, posterior).entropy())
        prior_log_prob = cast(Tensor, cast(Any, prior).log_prob(draws))
        return (-entropy - prior_log_prob.mean(0)).sum(1).mean()


def imq_mmd(latent: Tensor, prior: Tensor) -> Tensor:
    """Biased, nonnegative IMQ-kernel MMD squared, including singleton batches."""
    if latent.ndim != 2 or prior.shape != latent.shape or len(latent) == 0:
        raise ValueError("MMD requires equally shaped nonempty (N, D) tensors.")
    # Compute in float32 even under mixed precision.
    x, y = latent.float(), prior.float()
    scale = 2.0 * latent.shape[1]

    def kernel(a: Tensor, b: Tensor) -> Tensor:
        distance = a.square().sum(1)[:, None] + b.square().sum(1)[None] - 2 * a @ b.T
        return scale / (scale + distance.clamp_min(0))

    return (kernel(x, x).mean() + kernel(y, y).mean() - 2 * kernel(x, y).mean()).clamp_min(0)


def fisher_clustering(mu: Tensor, labels: Tensor, eps: float = 1e-4) -> Tensor:
    """Minimize within-class scatter relative to between-class scatter.

    Class means receive equal weight. An auxiliary classifier in the LitModule
    prevents the all-zero embedding from being an attractive collapsed solution.
    This supervised regularizer is an extension, not part of original InfoVAE.
    """
    classes = labels.unique()  # type: ignore[no-untyped-call]
    if classes.numel() < 2:
        return mu.sum() * 0
    groups = [mu[labels == label].float() for label in classes]
    centers = torch.stack([group.mean(0) for group in groups])
    within = torch.stack([(group - group.mean(0)).square().mean() for group in groups]).mean()
    between = (centers - centers.mean(0)).square().mean()
    return within / (between + eps)


def supervised_contrastive(mu: Tensor, labels: Tensor, temperature: float = 0.1) -> Tensor:
    """Single-view supervised contrastive loss on normalized posterior means.

    Same-class peers are positives; self pairs are excluded from both positives
    and the denominator. Anchors without positives are skipped. This follows the
    outside-log positive average of Khosla et al. (2020), without an extra head
    or augmented view that would confound the clustering-loss ablation.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Contrastive temperature must be positive and finite.")
    if mu.ndim != 2 or labels.ndim != 1 or len(mu) != len(labels):
        raise ValueError("Expected embeddings (N,D) and labels (N,).")
    if len(mu) < 2:
        return mu.sum() * 0
    normalized = F.normalize(mu.float(), dim=1)
    self_pairs = torch.eye(len(mu), dtype=torch.bool, device=mu.device)
    positives = labels[:, None].eq(labels[None, :]) & ~self_pairs
    counts = positives.sum(1)
    valid = counts > 0
    if not bool(valid.any()):
        return mu.sum() * 0
    logits = (normalized @ normalized.T) / temperature
    denominator = torch.logsumexp(logits.masked_fill(self_pairs, -torch.inf), dim=1)
    log_probability = logits - denominator[:, None]
    loss = -(log_probability * positives).sum(1) / counts.clamp_min(1)
    return loss[valid].mean()
