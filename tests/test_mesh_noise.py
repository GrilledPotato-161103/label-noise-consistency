"""Geometry, exact density, stable soft labels, and checkpoint-to-artifact checks."""

import csv
import json
from pathlib import Path
from typing import Any

import lightning
import numpy as np
import pytest
import torch
from scipy.spatial import ConvexHull
from scipy.stats import multivariate_normal

from src.data.components.label_noise.mesh import (
    fit_inflated_mesh,
    labels_from_likelihoods,
    load_membership_cache,
    membership_from_likelihoods,
    resolve_flip_rate,
    save_membership_cache,
)
from src.induce_mesh_noise import encode_contrastive_training, generate_mesh_noise, main
from src.models.phase1_module import Phase1VAELitModule
from tests.test_phase1_vae import TinyCIFAR


def cloud() -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Make nondegenerate small class clouds with reproducible overlap."""
    labels = np.repeat(np.arange(3), 12)
    points = np.random.default_rng(3).normal(size=(len(labels), 3)) + labels[:, None]
    return points, labels


def test_mesh_inflation_scales_hull_and_density_exactly() -> None:
    """Independent hull volumes and Gaussian mixtures verify the homothety identity."""
    points, labels = cloud()
    original = fit_inflated_mesh(points, labels, mesh_scale=1)
    inflated = fit_inflated_mesh(points, labels, mesh_scale=1.5)
    np.testing.assert_allclose(original.centers, inflated.centers)
    np.testing.assert_allclose(inflated.kernel_covariance, 2.25 * original.kernel_covariance)
    likelihood = inflated.log_likelihood(points, chunk_size=7)
    for target in range(3):
        mask = labels == target
        before, after = ConvexHull(points[mask]), ConvexHull(inflated.support[mask])
        assert after.volume == pytest.approx(before.volume * 1.5**3)
        assert after.area == pytest.approx(before.area * 1.5**2)
        inverse = original.centers[target] + (points - original.centers[target]) / 1.5
        expected = original.log_likelihood(inverse)[:, target] - 3 * np.log(1.5)
        np.testing.assert_allclose(likelihood[:, target], expected, atol=1e-10)
        mixture = np.mean(
            [
                multivariate_normal.pdf(points, mean=point, cov=inflated.kernel_covariance[target])
                for point in inflated.support[mask]
            ],
            axis=0,
        )
        np.testing.assert_allclose(likelihood[:, target], np.log(mixture), atol=1e-10)
    np.testing.assert_allclose(inflated.log_likelihood(points, 1), likelihood, atol=1e-10)
    # The density supports all original coordinates, including dimensions beyond 3D.
    high_dim = np.tile(points, (1, 11))[:, :32]
    assert fit_inflated_mesh(high_dim, labels).log_likelihood(high_dim).shape == (36, 3)


@pytest.mark.parametrize("rate", [0, 0.7, 1])
def test_soft_labels_and_exact_reproducible_flips(rate: float) -> None:
    """The budget changes only hard labels; every point retains its preassigned weights."""
    points, labels = cloud()
    density = fit_inflated_mesh(points, labels)
    likelihood = density.log_likelihood(points)
    result = labels_from_likelihoods(likelihood, labels, rate)
    replay = labels_from_likelihoods(likelihood, labels, rate)
    np.testing.assert_array_equal(result["noisy_labels"], replay["noisy_labels"])
    np.testing.assert_array_equal(result["selected_indices"], replay["selected_indices"])
    assert result["corrupted"].sum() == int(np.floor(rate * len(labels) + 0.5))
    np.testing.assert_allclose(result["soft_labels"].sum(1), 1)
    np.testing.assert_allclose(result["destination_probabilities"].sum(1), 1)
    assert not result["destination_probabilities"][np.arange(len(labels)), labels].any()
    expected = result["soft_labels"].copy()
    expected[np.arange(len(labels)), labels] = 0
    expected /= expected.sum(1, keepdims=True)
    np.testing.assert_allclose(result["destination_probabilities"], expected)
    np.testing.assert_array_equal(result["clean_labels"], labels)
    assert result["transition_counts"].sum() == len(labels)
    np.testing.assert_array_equal(result["transition_counts"].sum(1), [12, 12, 12])
    np.testing.assert_array_equal(
        result["soft_labels"], labels_from_likelihoods(likelihood, labels, 0)["soft_labels"]
    )


def test_replacements_follow_likelihoods_and_avoid_underflow() -> None:
    """Observe known categorical weights and preserve alternatives when own mass rounds to one."""
    labels = np.zeros(10000, dtype=np.int64)
    likelihood = np.tile([10000.0, -10000.0, -10001.0], (len(labels), 1))
    result = labels_from_likelihoods(likelihood, labels, 1)
    assert (result["soft_labels"][:, 0] == 1).all()
    expected = 1 / (1 + np.exp(-1))
    np.testing.assert_allclose(result["destination_probabilities"][:, 1], expected)
    assert np.mean(result["noisy_labels"] == 1) == pytest.approx(expected, abs=0.02)
    warmer = labels_from_likelihoods(likelihood, labels, 1, temperature=2)
    assert warmer["destination_probabilities"][0, 1] < expected


@pytest.mark.parametrize(
    "option,value",
    [
        ("mesh_scale", 0.9),
        ("mesh_scale", np.inf),
        ("bandwidth_factor", 0),
        ("bandwidth_factor", np.nan),
        ("shrinkage", -1),
        ("ridge", 0),
        ("ridge", np.inf),
    ],
)
def test_invalid_geometry_parameters(option: str, value: float) -> None:
    points, labels = cloud()
    with pytest.raises(ValueError):
        fit_inflated_mesh(points, labels, **{option: value})


@pytest.mark.parametrize(
    "case", ["empty", "flat", "nan", "float_labels", "gap", "one_class", "shape"]
)
def test_invalid_cloud(case: str) -> None:
    points, labels = cloud()
    if case == "empty":
        points, labels = points[:0], labels[:0]
    elif case == "flat":
        points = points[:, :0]
    elif case == "nan":
        points[0, 0] = np.nan
    elif case == "float_labels":
        labels = labels.astype(float)
    elif case == "gap":
        labels += 1
    elif case == "one_class":
        labels[:] = 0
    else:
        labels = labels[:-1]
    with pytest.raises(ValueError):
        fit_inflated_mesh(points, labels)


@pytest.mark.parametrize(
    "case", ["query", "chunk", "nan", "label", "rate", "temperature", "shape", "float"]
)
def test_invalid_scoring(case: str) -> None:
    points, labels = cloud()
    density = fit_inflated_mesh(points, labels)
    if case in {"query", "chunk"}:
        with pytest.raises(ValueError):
            density.log_likelihood(
                points[:, :2] if case == "query" else points,
                chunk_size=0 if case == "chunk" else 1,
            )
        return
    likelihood = density.log_likelihood(points)
    options: dict[str, Any] = {}
    if case == "nan":
        likelihood[0, 0] = np.nan
    elif case == "label":
        labels[0] = 3
    elif case == "rate":
        options["noise_rate"] = 1.1
    elif case == "temperature":
        options["temperature"] = 0
    elif case == "shape":
        likelihood = likelihood[:1]
    else:
        labels = labels.astype(float)
    with pytest.raises(ValueError):
        labels_from_likelihoods(likelihood, labels, **options)


def test_singular_class_cloud_remains_finite() -> None:
    density = fit_inflated_mesh(np.zeros((2, 32)), np.array([0, 1]))
    assert np.isfinite(density.log_likelihood(np.zeros((1, 32)))).all()


def save_checkpoint(path: Path, contrastive: bool = True) -> Phase1VAELitModule:
    """Serialize a real Lightning-compatible checkpoint without a training job."""
    model = Phase1VAELitModule(
        latent_dim=4, base_channels=4, clustering_loss="contrastive" if contrastive else "fisher"
    )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": lightning.__version__,
        },
        path,
    )
    return model.eval()


def test_checkpoint_to_noise_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only training images are loaded, using actual checkpoint weights with native indices."""
    torch.set_num_threads(2)
    loaded_splits: list[bool] = []

    def dataset(root: str, train: bool, download: bool) -> TinyCIFAR:
        loaded_splits.append(train)
        assert not download
        return TinyCIFAR(train)

    monkeypatch.setattr("src.induce_mesh_noise.CIFAR10", dataset)
    checkpoint = tmp_path / "contrastive.ckpt"
    model = save_checkpoint(checkpoint)
    output = tmp_path / "noise"
    generate_mesh_noise(checkpoint, output, noise_rate=0.7, batch_size=10, device="cpu")
    assert loaded_splits == [True]
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["complete"] and not manifest["test_split_used"]
    assert manifest["flipped_samples"] == 28 and manifest["noise_rate_realized"] == 0.7
    assert len(manifest["checkpoint_sha256"]) == 64
    with np.load(output / "noisy_labels.npz", allow_pickle=False) as result:
        assert result["mu"].shape == (40, 4)
        assert result["soft_labels"].shape == (40, 10)
        np.testing.assert_array_equal(result["sample_index"], np.arange(40))
        np.testing.assert_allclose(result["soft_labels"].sum(1), 1)
        from torchvision.transforms.functional import to_tensor

        expected, _ = model.vae.encode(to_tensor(TinyCIFAR(True)[0][0]).unsqueeze(0))
        np.testing.assert_allclose(result["mu"][:1], expected.detach().numpy(), atol=1e-6)
    with (output / "labels.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 40 and "flip_weight_airplane" in rows[0]
    with np.load(output / "inflated_distributions.npz") as mesh:
        assert mesh["support"].shape == (40, 4)
    assert (output / "training_latents.npz").exists()
    assert (output / "requirements-freeze.txt").exists()
    with pytest.raises(FileExistsError):
        generate_mesh_noise(checkpoint, output)
    with pytest.raises(FileNotFoundError):
        generate_mesh_noise(tmp_path / "absent", tmp_path / "absent_output")
    for parameters in ({"mesh_scale": 0}, {"noise_rate": 2}, {"bandwidth_factor": 0}):
        with pytest.raises(ValueError):
            generate_mesh_noise(checkpoint, tmp_path / "invalid", **parameters)
    with pytest.raises(ValueError, match="contrastive"):
        save_checkpoint(tmp_path / "fisher.ckpt", contrastive=False)
        encode_contrastive_training(tmp_path / "fisher.ckpt", tmp_path)
    with pytest.raises(ValueError):
        encode_contrastive_training(checkpoint, tmp_path, batch_size=0)
    with pytest.raises(ValueError):
        encode_contrastive_training(checkpoint, tmp_path, device="bogus")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "induce_mesh_noise",
            "--checkpoint",
            str(checkpoint),
            "--device",
            "cpu",
            "--selection-mode",
            "entropy_rank",
            "--flip-percent",
            "50",
            "--membership-cache-dir",
            str(tmp_path / "kde_cache"),
        ],
    )
    main()
    manifests = list((tmp_path / "outputs").glob("phase_2_mesh_*/manifest.json"))
    assert len(manifests) == 1
    cli_manifest = json.loads(manifests[0].read_text())
    assert cli_manifest["selection_mode"] == "entropy_rank"
    assert cli_manifest["flipped_samples"] == 20
    assert cli_manifest["flip_percent_realized"] == pytest.approx(50.0)
    cached_npz = list((tmp_path / "kde_cache").glob("kde_membership_*.npz"))
    assert len(cached_npz) == 1

    # Reusing the cached memberships directly needs no checkpoint and skips VAE encoding.
    reused_out = tmp_path / "reused_entropy"
    generate_mesh_noise(
        None,
        reused_out,
        membership_cache=cached_npz[0],
        flip_percent=25.0,
        selection_mode="entropy_rank",
        seed=42,
    )
    reused_manifest = json.loads((reused_out / "manifest.json").read_text())
    assert reused_manifest["membership_cache_reused"] is True
    assert reused_manifest["flipped_samples"] == 10
    assert reused_manifest["mean_flipped_entropy_nats"] >= reused_manifest["mean_unflipped_entropy_nats"]


def test_entropy_rank_selection_and_membership_cache(tmp_path: Path) -> None:
    """Entropy-rank selects top-entropy samples deterministically, including underflow ties."""
    points, labels = cloud()
    likelihood = fit_inflated_mesh(points, labels).log_likelihood(points)
    mem = membership_from_likelihoods(likelihood, labels)
    assert mem["membership_entropy"].shape == (len(labels),)
    assert np.array_equal(np.sort(mem["entropy_rank"]), np.arange(len(labels)))

    res = labels_from_likelihoods(
        likelihood, labels, noise_rate=None, flip_percent=25.0, selection_mode="entropy_rank"
    )
    assert int(res["corrupted"].sum()) == 9
    assert set(res["entropy_rank"][res["corrupted"]].tolist()) == set(range(9))
    assert res["membership_entropy"][res["corrupted"]].min() >= res["membership_entropy"][
        ~res["corrupted"]
    ].max() - 1e-12

    # When float64 soft entropy underflows to 0 for all points (gap > 750), log-space odds breaks ties.
    sharp_ll = np.array(
        [
            [2000.0, 0.0, -50.0],    # gap 2000 (most certain)
            [2000.0, 1200.0, 0.0],   # gap 800  (most ambiguous)
            [2000.0, 600.0, 0.0],    # gap 1400 (middle)
        ]
    )
    sharp_labels = np.array([0, 0, 0], dtype=np.int64)
    sharp_mem = membership_from_likelihoods(sharp_ll, sharp_labels)
    assert np.all(sharp_mem["membership_entropy"] == 0.0)
    np.testing.assert_array_equal(sharp_mem["entropy_rank"], [2, 0, 1])

    # Save & reload membership cache in shuffled order -> aligned to 0..N-1.
    order = np.random.default_rng(5).permutation(len(labels))
    cache_file = tmp_path / "memberships.npz"
    saved_meta = save_membership_cache(cache_file, order, labels[order], likelihood[order])
    assert len(saved_meta["cache_sha256"]) == 64
    loaded, loaded_meta = load_membership_cache(cache_file, expected_clean_labels=labels)
    assert loaded_meta["cache_sha256"] == saved_meta["cache_sha256"]
    np.testing.assert_allclose(loaded["soft_labels"], mem["soft_labels"])
    np.testing.assert_array_equal(loaded["entropy_rank"], mem["entropy_rank"])

    assert resolve_flip_rate(flip_percent=35.0) == pytest.approx(0.35)
    with pytest.raises(ValueError):
        resolve_flip_rate(noise_rate=0.4, flip_percent=50.0)
    with pytest.raises(ValueError):
        labels_from_likelihoods(likelihood, labels, selection_mode="bogus")  # type: ignore[arg-type]
