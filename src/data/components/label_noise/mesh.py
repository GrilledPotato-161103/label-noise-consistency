"""Homothetic empirical class meshes, cached KDE memberships, and label induction.

The hull is represented implicitly by its complete point cloud. Scaling every
point scales its convex hull exactly, without enumerating exponentially many
32D facets. A Gaussian KDE supplies class-distribution memberships; those
memberships and their entropies can be cached once and reused across arbitrary
flip fractions and selection strategies (uniform random or descending
membership-entropy rank).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist
from scipy.special import logsumexp, xlogy

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
SelectionMode = Literal["random", "entropy_rank"]

MEMBERSHIP_CACHE_VERSION = 1


@dataclass(frozen=True)
class InflatedMeshDistribution:
    """Equal-weight empirical KDE components after center-preserving inflation."""

    support: FloatArray
    labels: IntArray
    centers: FloatArray
    kernel_covariance: FloatArray
    counts: IntArray
    mesh_scale: float

    def log_likelihood(self, points: NDArray[Any], chunk_size: int = 512) -> FloatArray:
        """Evaluate every query under every class KDE with bounded pairwise memory."""
        query = np.asarray(points, dtype=np.float64)
        if (
            query.ndim != 2
            or query.shape[1] != self.support.shape[1]
            or not np.isfinite(query).all()
        ):
            raise ValueError("Queries must be finite (N,D) points matching the mesh dimension.")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer.")
        result = np.empty((len(query), len(self.counts)), dtype=np.float64)
        dim = query.shape[1]
        for target, count in enumerate(self.counts):
            factor = np.linalg.cholesky(self.kernel_covariance[target])
            support = np.linalg.solve(
                factor, (self.support[self.labels == target] - self.centers[target]).T
            ).T
            normalizer = (
                np.log(count) + np.log(np.diag(factor)).sum() + 0.5 * dim * np.log(2 * np.pi)
            )
            for start in range(0, len(query), chunk_size):
                stop = min(start + chunk_size, len(query))
                whitened = np.linalg.solve(factor, (query[start:stop] - self.centers[target]).T).T
                squared = cdist(whitened, support, metric="sqeuclidean")
                result[start:stop, target] = logsumexp(-0.5 * squared, axis=1) - normalizer
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite KDE likelihoods; check latent magnitude and bandwidth.")
        return result


def resolve_flip_rate(
    noise_rate: float | None = None,
    flip_percent: float | None = None,
    default: float = 0.7,
) -> float:
    """Resolve flip fraction in [0, 1] from either a fraction or percentage argument."""
    if noise_rate is not None and flip_percent is not None:
        rate = float(noise_rate)
        pct_rate = float(flip_percent) / 100.0
        if not np.isclose(rate, pct_rate, rtol=0.0, atol=1e-9):
            raise ValueError(
                "Specify either noise_rate (in [0, 1]) or flip_percent (in [0, 100]), not conflicting values."
            )
        resolved = rate
    elif flip_percent is not None:
        if isinstance(flip_percent, bool) or not np.isfinite(flip_percent):
            raise ValueError("flip_percent must be a finite number in [0, 100].")
        if not 0.0 <= float(flip_percent) <= 100.0:
            raise ValueError("flip_percent must be in [0, 100].")
        resolved = float(flip_percent) / 100.0
    elif noise_rate is not None:
        if isinstance(noise_rate, bool) or not np.isfinite(noise_rate):
            raise ValueError("noise_rate must be a finite number in [0, 1].")
        resolved = float(noise_rate)
    else:
        resolved = float(default)
    if not np.isfinite(resolved) or not 0.0 <= resolved <= 1.0:
        raise ValueError("noise_rate must be in [0, 1] (or flip_percent in [0, 100]).")
    return resolved


def fit_inflated_mesh(
    points: NDArray[Any],
    labels: NDArray[Any],
    mesh_scale: float = 1.5,
    bandwidth_factor: float = 1.0,
    shrinkage: float = 0.05,
    ridge: float = 1e-4,
) -> InflatedMeshDistribution:
    """Scale each empirical hull and its KDE bandwidth about the class mean.

    Each original kernel covariance is Scott's factor squared times the shrunk
    population covariance of posterior means. No encoder variance is added.
    Inflation multiplies support offsets by s and kernel covariance by s**2,
    so p_s(z|c) = p_1(center_c + (z-center_c)/s|c) / s**D exactly.
    """
    cloud = np.asarray(points, dtype=np.float64)
    targets = np.asarray(labels)
    if (
        cloud.ndim != 2
        or not len(cloud)
        or cloud.shape[1] < 1
        or not np.isfinite(cloud).all()
        or targets.shape != (len(cloud),)
        or not np.issubdtype(targets.dtype, np.integer)
    ):
        raise ValueError("Expected nonempty finite points (N,D) and integer labels (N,).")
    classes = np.unique(targets)
    if len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("All classes must be present with contiguous labels starting at zero.")
    if not np.isfinite(mesh_scale) or mesh_scale < 1:
        raise ValueError("mesh_scale must be finite and at least one.")
    if not np.isfinite(bandwidth_factor) or bandwidth_factor <= 0:
        raise ValueError("bandwidth_factor must be finite and positive.")
    if not 0 <= shrinkage <= 1 or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("shrinkage must be in [0,1] and ridge finite and positive.")
    dim = cloud.shape[1]
    centers = np.empty((len(classes), dim), dtype=np.float64)
    kernels = np.empty((len(classes), dim, dim), dtype=np.float64)
    support = np.empty_like(cloud)
    counts = np.bincount(targets).astype(np.int64)
    for target, count in enumerate(counts):
        mask = targets == target
        centers[target] = cloud[mask].mean(0)
        centered = cloud[mask] - centers[target]
        covariance = centered.T @ centered / count
        regularized = (1 - shrinkage) * covariance + (
            shrinkage * np.trace(covariance) / dim + ridge
        ) * np.eye(dim)
        bandwidth = bandwidth_factor * count ** (-1 / (dim + 4))
        kernels[target] = (mesh_scale * bandwidth) ** 2 * regularized
        support[mask] = centers[target] + mesh_scale * centered
    if not np.isfinite(support).all() or not np.isfinite(kernels).all():
        raise ValueError("Inflation overflowed; reduce mesh scale or latent magnitude.")
    return InflatedMeshDistribution(
        support, targets.astype(np.int64, copy=True), centers, kernels, counts, mesh_scale
    )


def membership_from_likelihoods(
    log_likelihood: NDArray[Any],
    labels: NDArray[Any],
    temperature: float = 1.0,
) -> dict[str, NDArray[Any]]:
    """Compute per-sample class-distribution memberships, entropies, and entropy ranks.

    Returns soft class memberships ``soft_labels``, conditional off-class
    destination weights ``destination_probabilities``, Shannon entropy in nats
    ``membership_entropy``, normalized entropy in ``[0, 1]``
    ``membership_entropy_normalized``, and 0-based descending ``entropy_rank``
    (rank 0 = highest entropy / most ambiguous sample). When float64 soft
    entropy saturates at 0, ties are broken in log space by descending
    off-class log-odds ``logsumexp_{c != y} score_c - score_y``, then by index.
    """
    likelihood = np.asarray(log_likelihood, dtype=np.float64)
    clean = np.asarray(labels)
    if (
        likelihood.ndim != 2
        or not len(likelihood)
        or likelihood.shape[1] < 2
        or not np.isfinite(likelihood).all()
        or clean.shape != (len(likelihood),)
        or not np.issubdtype(clean.dtype, np.integer)
        or ((clean < 0) | (clean >= likelihood.shape[1])).any()
    ):
        raise ValueError("Expected finite (N,C) likelihoods and valid integer labels (N,).")
    if isinstance(temperature, bool) or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive.")

    n_samples, n_classes = likelihood.shape
    rows = np.arange(n_samples)
    # Subtract row max before scaling to avoid overflow for large log offsets.
    scores = (likelihood - likelihood.max(axis=1, keepdims=True)) / temperature
    soft = np.exp(scores - logsumexp(scores, axis=1, keepdims=True))
    entropy = np.maximum(-xlogy(soft, soft).sum(axis=1), 0.0)
    normalized_entropy = entropy / np.log(n_classes)

    off_scores = scores.copy()
    off_scores[rows, clean] = -np.inf
    off_lse = logsumexp(off_scores, axis=1)
    destinations = np.exp(off_scores - off_lse[:, None])
    if not np.isfinite(destinations).all():
        raise ValueError("Temperature is too small for finite replacement probabilities.")

    # Secondary log-space ambiguity score preserves ordering even if soft entropy underflows to 0.
    log_offclass_odds = off_lse - scores[rows, clean]
    order = np.lexsort((rows, -log_offclass_odds, -entropy))
    entropy_rank = np.empty(n_samples, dtype=np.int64)
    entropy_rank[order] = np.arange(n_samples, dtype=np.int64)

    return cast(
        dict[str, NDArray[Any]],
        {
            "clean_labels": clean.astype(np.int64, copy=True),
            "class_log_likelihood": likelihood.copy(),
            "soft_labels": soft,
            "destination_probabilities": destinations,
            "membership_entropy": entropy,
            "membership_entropy_normalized": normalized_entropy,
            "entropy_rank": entropy_rank,
        },
    )


def labels_from_likelihoods(
    log_likelihood: NDArray[Any],
    labels: NDArray[Any],
    noise_rate: float | None = 0.7,
    temperature: float = 1.0,
    seed: int = 42,
    selection_mode: SelectionMode = "random",
    flip_percent: float | None = None,
) -> dict[str, NDArray[Any]]:
    """Assign noisy labels from KDE likelihoods via random or entropy-rank selection.

    Args:
        log_likelihood: Per-sample class log-likelihood matrix ``(N, C)``.
        labels: Clean integer class labels ``(N,)``.
        noise_rate: Fraction of samples to flip in ``[0, 1]`` (ignored when
            ``flip_percent`` is supplied and ``noise_rate`` is ``None``).
        temperature: Positive softmax temperature applied to log-likelihoods.
        seed: Random seed for uniform selection (when ``selection_mode="random"``)
            and destination sampling from conditional off-class memberships.
        selection_mode: ``"random"`` selects ``floor(rate * N + 0.5)`` samples
            uniformly without replacement; ``"entropy_rank"`` selects the top
            ``floor(rate * N + 0.5)`` samples with highest membership entropy.
        flip_percent: Optional percentage of samples to flip in ``[0, 100]``.
    """
    if selection_mode not in ("random", "entropy_rank"):
        raise ValueError("selection_mode must be 'random' or 'entropy_rank'.")
    resolved_rate = resolve_flip_rate(
        noise_rate=None if (flip_percent is not None and noise_rate == 0.7) else noise_rate,
        flip_percent=flip_percent,
        default=0.7,
    )
    membership = membership_from_likelihoods(log_likelihood, labels, temperature=temperature)
    clean = membership["clean_labels"]
    destinations = membership["destination_probabilities"]
    entropy_rank = membership["entropy_rank"]

    rng = np.random.default_rng(seed)
    budget = int(np.floor(resolved_rate * len(clean) + 0.5))
    if selection_mode == "random":
        selected = rng.choice(len(clean), size=budget, replace=False).astype(np.int64)
    else:
        # Top-budget samples ordered by descending membership entropy (rank 0 .. budget - 1).
        selected = np.argsort(entropy_rank)[:budget].astype(np.int64)

    noisy = clean.copy()
    n_classes = destinations.shape[1]
    for index in selected:
        noisy[index] = rng.choice(n_classes, p=destinations[index])
    changed = noisy != clean
    transitions = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(transitions, (clean, noisy), 1)
    return cast(
        dict[str, NDArray[Any]],
        {
            **membership,
            "noisy_labels": noisy,
            "corrupted": changed,
            "selected_indices": selected,
            "transition_counts": transitions,
        },
    )


def membership_cache_key(identity: dict[str, Any]) -> str:
    """Compute a stable short cache identifier from membership-generation settings."""
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


def save_membership_cache(
    cache_path: Path,
    sample_index: NDArray[Any],
    clean_labels: NDArray[Any],
    class_log_likelihood: NDArray[Any],
    temperature: float = 1.0,
    metadata: dict[str, Any] | None = None,
    extra_arrays: dict[str, NDArray[Any]] | None = None,
) -> dict[str, Any]:
    """Persist per-sample class-distribution membership scores in canonical native order."""
    ids = np.asarray(sample_index, dtype=np.int64)
    clean = np.asarray(clean_labels, dtype=np.int64)
    likelihood = np.asarray(class_log_likelihood, dtype=np.float64)
    size = len(clean)
    if ids.shape != (size,) or not np.array_equal(np.sort(ids), np.arange(size)):
        raise ValueError("sample_index must cover 0..N-1 exactly once.")
    order = np.argsort(ids)
    aligned_ids = ids[order]
    aligned_clean = clean[order]
    aligned_likelihood = likelihood[order]
    membership = membership_from_likelihoods(
        aligned_likelihood, aligned_clean, temperature=temperature
    )

    arrays: dict[str, NDArray[Any]] = {
        "sample_index": aligned_ids,
        **membership,
    }
    if extra_arrays:
        for key, value in extra_arrays.items():
            arr = np.asarray(value)
            if len(arr) == size and key not in arrays:
                arrays[key] = arr[order]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = cache_path.with_suffix(".pending.npz")
    np.savez_compressed(tmp_npz, **cast(dict[str, Any], arrays))
    tmp_npz.replace(cache_path)

    with cache_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    record: dict[str, Any] = {
        "schema_version": MEMBERSHIP_CACHE_VERSION,
        "cache_path": str(cache_path.resolve()),
        "cache_sha256": digest,
        "samples": int(size),
        "num_classes": int(aligned_likelihood.shape[1]),
        "temperature": float(temperature),
        "mean_soft_clean_probability": float(
            membership["soft_labels"][np.arange(size), aligned_clean].mean()
        ),
        "mean_membership_entropy_nats": float(membership["membership_entropy"].mean()),
        "mean_membership_entropy_normalized": float(
            membership["membership_entropy_normalized"].mean()
        ),
        **(metadata or {}),
    }
    meta_path = cache_path.with_suffix(".json")
    tmp_json = cache_path.with_suffix(".pending.json")
    tmp_json.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    tmp_json.replace(meta_path)
    return record


def load_membership_cache(
    path: Path,
    expected_clean_labels: NDArray[Any] | None = None,
    temperature: float = 1.0,
) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """Load cached class-distribution memberships from a cache or mesh artifact NPZ.

    Accepts either a dedicated cache written by :func:`save_membership_cache` or
    an existing ``noisy_labels.npz`` containing ``class_log_likelihood``. All
    returned arrays are aligned to native index order ``0..N-1``.
    """
    cache_path = Path(path)
    if not cache_path.is_file():
        raise FileNotFoundError(cache_path)
    with cache_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with np.load(cache_path, allow_pickle=False) as archive:
        required = {"sample_index", "clean_labels"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"Membership cache is missing required arrays: {sorted(missing)}.")
        ids = archive["sample_index"]
        clean = archive["clean_labels"]
        size = len(clean)
        if (
            ids.shape != (size,)
            or clean.shape != (size,)
            or not np.issubdtype(ids.dtype, np.integer)
            or not np.issubdtype(clean.dtype, np.integer)
            or not np.array_equal(np.sort(ids), np.arange(size))
        ):
            raise ValueError("Membership cache must cover every native index 0..N-1 once.")
        order = np.argsort(ids)
        aligned_ids = ids[order].astype(np.int64, copy=True)
        aligned_clean = clean[order].astype(np.int64, copy=True)
        if expected_clean_labels is not None:
            expected = np.asarray(expected_clean_labels, dtype=np.int64)
            if not np.array_equal(aligned_clean, expected):
                raise ValueError(
                    "Cached clean labels do not match official dataset labels at sample_index."
                )

        if "class_log_likelihood" in archive.files:
            aligned_likelihood = archive["class_log_likelihood"][order].astype(
                np.float64, copy=True
            )
            membership = membership_from_likelihoods(
                aligned_likelihood, aligned_clean, temperature=temperature
            )
        else:
            raise ValueError(
                "Membership cache does not contain 'class_log_likelihood'; cannot recompute or rank memberships."
            )

        data: dict[str, NDArray[Any]] = {
            "sample_index": aligned_ids,
            **membership,
        }
        for optional in ("mu", "logvar", "noisy_labels"):
            if optional in archive.files:
                data[optional] = archive[optional][order]

    meta_path = cache_path.with_suffix(".json")
    meta: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    )
    meta.update(
        {
            "cache_path": str(cache_path.resolve()),
            "cache_sha256": digest,
            "samples": int(size),
            "num_classes": int(data["class_log_likelihood"].shape[1]),
            "temperature": float(temperature),
            "mean_soft_clean_probability": float(
                data["soft_labels"][np.arange(size), aligned_clean].mean()
            ),
            "mean_membership_entropy_nats": float(data["membership_entropy"].mean()),
            "mean_membership_entropy_normalized": float(
                data["membership_entropy_normalized"].mean()
            ),
        }
    )
    return data, meta
