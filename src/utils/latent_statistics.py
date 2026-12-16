"""Classwise aggregate posteriors and regularized pairwise Fisher separation."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def classwise_statistics(
    mu: NDArray[Any],
    logvar: NDArray[Any],
    labels: NDArray[Any],
    num_classes: int,
    shrinkage: float = 0.05,
    ridge: float = 1e-4,
) -> dict[str, NDArray[Any]]:
    """Moment-match q(z|y) including encoder uncertainty via total covariance.

    ``mean_covariance`` describes the cloud of posterior means (population
    covariance). ``posterior_covariance`` adds mean diagonal posterior variance.
    The latter is shrunk toward its isotropic trace and regularized for Fisher
    solves. The exact empirical point clouds remain available in separate NPZs.
    """
    means = np.asarray(mu, dtype=np.float64)
    variances = np.exp(np.asarray(logvar, dtype=np.float64))
    targets = np.asarray(labels)
    if means.ndim != 2 or means.shape != variances.shape or targets.shape != (len(means),):
        raise ValueError("Expected mu/logvar (N,D) and labels (N,).")
    if not np.isfinite(means).all() or not np.isfinite(variances).all():
        raise ValueError("Latents and posterior variances must be finite.")
    if not 0 <= shrinkage <= 1 or ridge <= 0 or num_classes < 2:
        raise ValueError("Invalid shrinkage, ridge, or class count.")
    if (
        not np.issubdtype(targets.dtype, np.integer)
        or ((targets < 0) | (targets >= num_classes)).any()
    ):
        raise ValueError("Labels must be integer local class indices.")
    dim = means.shape[1]
    counts = np.bincount(targets.astype(np.int64), minlength=num_classes)
    present = np.flatnonzero(counts)
    centers = np.zeros((num_classes, dim), dtype=np.float64)
    mean_covariance = np.zeros((num_classes, dim, dim), dtype=np.float64)
    posterior_covariance = np.zeros_like(mean_covariance)
    regularized = np.zeros_like(mean_covariance)
    identity = np.eye(dim)
    for label in present:
        group = means[targets == label]
        centers[label] = group.mean(0)
        centered = group - centers[label]
        mean_covariance[label] = centered.T @ centered / len(group)
        posterior_covariance[label] = mean_covariance[label] + np.diag(
            variances[targets == label].mean(0)
        )
        scale = np.trace(posterior_covariance[label]) / dim
        regularized[label] = (1 - shrinkage) * posterior_covariance[label] + (
            shrinkage * scale + ridge
        ) * identity
    fisher = np.zeros((num_classes, num_classes), dtype=np.float64)
    valid_pairs = np.zeros((num_classes, num_classes), dtype=np.bool_)
    for i in present:
        for j in present:
            delta = centers[i] - centers[j]
            pooled = (regularized[i] + regularized[j]) / 2
            fisher[i, j] = max(float(delta @ np.linalg.solve(pooled, delta)), 0.0)
            valid_pairs[i, j] = True
    impurity = np.where(valid_pairs, 1 / (1 + fisher), 0.0)
    return {
        "counts": counts,
        "present": counts > 0,
        "means": centers,
        "mean_covariance": mean_covariance,
        "posterior_covariance": posterior_covariance,
        "regularized_covariance": regularized,
        "fisher": fisher,
        "impurity": impurity,
        "valid_pairs": valid_pairs,
    }
