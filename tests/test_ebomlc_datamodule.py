"""Standardized EBOMLC CIFAR-10 datamodule, KDE membership caching, and flip-mode checks."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hydra import compose, initialize
from hydra.utils import instantiate
from lightning import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from src.data.components.label_noise.mesh import fit_inflated_mesh
from src.data.datamodule.ebomlc import EBOMLCCIFAR10DataModule
from src.models.components.label_correction import (
    LabelCorrectionNetwork,
    TinyImageClassifier,
)
from src.models.ebomlc_module import EBOMLCLitModule
from src.optim.ebomlc import EBOMLC
from src.utils.loggers.artifact_training import ArtifactTrainingReport
from src.utils.loggers.ebomlc import EBOMLCLogger


class NativeCIFAR:
    """Native torchvision-like arrays with separate train/test pixel identities."""

    def __init__(self, train: bool) -> None:
        self.classes = [f"class_{label}" for label in range(10)]
        self.targets = list(range(10)) * (6 if train else 2)
        self.data = np.random.default_rng(42 if train else 55).integers(
            0, 256, size=(len(self.targets), 32, 32, 3), dtype=np.uint8
        )


@pytest.fixture
def kde_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Saved archive with both pre-saved noisy labels and KDE class log-likelihoods."""
    monkeypatch.setattr(
        "src.data.datamodule.ebomlc.CIFAR10",
        lambda root, train, download: NativeCIFAR(train),
    )
    clean = np.asarray(NativeCIFAR(True).targets, dtype=np.int64)
    rng = np.random.default_rng(17)
    points = rng.normal(size=(len(clean), 4)) + (clean % 10)[:, None] * 0.6
    likelihood = fit_inflated_mesh(points, clean, mesh_scale=1.5).log_likelihood(points)
    noisy = clean.copy()
    noisy[:42] = (clean[:42] + 1) % 10
    order = np.random.default_rng(9).permutation(len(clean))
    path = tmp_path / "noisy.npz"
    np.savez_compressed(
        path,
        sample_index=order,
        clean_labels=clean[order],
        noisy_labels=noisy[order],
        class_log_likelihood=likelihood[order],
    )
    return path


def test_native_indices_disjoint_splits_and_saved_mode(kde_artifact: Path) -> None:
    dm = EBOMLCCIFAR10DataModule(
        membership_cache_path=str(kde_artifact),
        selection_mode="saved",
        batch_size=8,
    )
    for loader in (dm.train_dataloader, dm.val_dataloader, dm.test_dataloader):
        with pytest.raises(RuntimeError):
            loader()
    dm.setup("fit")
    assert dm.num_classes == 10
    assert dm.metadata["artifact_noise_rate"] == pytest.approx(0.7)
    assert dm.metadata["selection_mode"] == "saved"
    assert dm.membership_cache is not None
    assert dm.membership_cache["soft_labels"].shape == (60, 10)
    assert dm.membership_cache["entropy_rank"].shape == (60,)
    groups = list(dm.split_indices.values())
    assert len(np.unique(np.concatenate(groups))) == 60
    assert [len(group) for group in groups] == [10, 10, 40]
    assert dm.noisy_train is not None and dm.clean_train is not None
    original = dm.noisy_train
    dm.setup("test")
    assert dm.noisy_train is original
    for offset, native in enumerate(dm.split_indices["noisy_training_indices"]):
        inputs, observed, clean = dm.noisy_train[offset]
        expected = (native % 10 + 1) % 10 if native < 42 else native % 10
        assert observed == expected and clean == native % 10
        assert inputs.shape == (3, 32, 32)
    for labels in (dm.clean_train, dm.validation):
        assert labels is not None
        assert np.bincount([int(labels[i][1]) for i in range(len(labels))]).tolist() == [1] * 10
    assert len(dm.test_dataloader().dataset) == 20
    assert len(dm.val_dataloader().dataset) == 10
    other = EBOMLCCIFAR10DataModule(
        membership_cache_path=str(kde_artifact),
        selection_mode="saved",
        batch_size=8,
    )
    other.setup()
    for key, indices in dm.split_indices.items():
        np.testing.assert_array_equal(other.split_indices[key], indices)
    loader = dm.train_dataloader()
    first = next(iter(loader))[0]
    assert len(first["noisy"]) == 3 and len(first["clean"]) == 2


def test_kde_membership_cache_random_vs_entropy_rank_and_flip_percent(
    kde_artifact: Path, tmp_path: Path
) -> None:
    cache_dir = tmp_path / "kde_cache"
    dm_rand = EBOMLCCIFAR10DataModule(
        membership_cache_path=str(kde_artifact),
        membership_cache_dir=str(cache_dir),
        selection_mode="random",
        flip_percent=40.0,
        batch_size=8,
    )
    dm_rand.setup()
    assert dm_rand.observed_labels is not None
    assert dm_rand.membership_cache is not None
    clean = dm_rand.membership_cache["clean_labels"]
    assert int((dm_rand.observed_labels != clean).sum()) == 24
    assert dm_rand.metadata["selection_mode"] == "random"
    assert dm_rand.metadata["flip_percent_requested"] == pytest.approx(40.0)
    cached_files = list(cache_dir.glob("kde_membership_*.npz"))
    assert len(cached_files) == 1
    assert cached_files[0].with_suffix(".json").is_file()

    # Reuse the cached membership file directly with entropy_rank and a different percentage.
    dm_ent = EBOMLCCIFAR10DataModule(
        membership_cache_path=str(cached_files[0]),
        membership_cache_dir=str(cache_dir),
        selection_mode="entropy_rank",
        flip_percent=30.0,
        batch_size=8,
    )
    dm_ent.setup()
    assert dm_ent.observed_labels is not None
    assert dm_ent.membership_cache is not None
    corrupted = dm_ent.observed_labels != clean
    assert int(corrupted.sum()) == 18
    ranks = dm_ent.membership_cache["entropy_rank"]
    # Every flipped sample must be strictly in the top-18 entropy rank (0..17).
    assert set(ranks[corrupted].tolist()) == set(range(18))
    entropy = dm_ent.membership_cache["membership_entropy"]
    assert entropy[corrupted].min() >= entropy[~corrupted].max() - 1e-12
    assert dm_ent.metadata["mean_flipped_entropy_nats"] >= dm_ent.metadata["mean_unflipped_entropy_nats"]


def test_state_dict_persists_loader_rng(kde_artifact: Path, tmp_path: Path) -> None:
    dm = EBOMLCCIFAR10DataModule(
        membership_cache_path=str(kde_artifact),
        membership_cache_dir=str(tmp_path / "cache"),
        selection_mode="random",
        noise_rate=0.5,
        batch_size=8,
    )
    dm.setup()
    first_epoch_loader = dm.train_dataloader()
    _ = list(first_epoch_loader)
    saved = dm.state_dict()
    expected_next = [batch["noisy"][1].tolist() for batch, _, _ in dm.train_dataloader()]

    restored = EBOMLCCIFAR10DataModule(
        membership_cache_path=str(kde_artifact),
        membership_cache_dir=str(tmp_path / "cache"),
        selection_mode="random",
        noise_rate=0.5,
        batch_size=8,
    )
    restored.setup()
    restored.load_state_dict(saved)
    actual_next = [batch["noisy"][1].tolist() for batch, _, _ in restored.train_dataloader()]
    assert actual_next == expected_next


@pytest.mark.parametrize("case", ["duplicate", "clean", "range", "length", "float"])
def test_reject_misaligned_artifacts(kde_artifact: Path, case: str) -> None:
    with np.load(kde_artifact) as archive:
        values = {key: archive[key] for key in archive.files}
    if case == "duplicate":
        values["sample_index"][0] = values["sample_index"][1]
    elif case == "clean":
        values["clean_labels"][0] = (values["clean_labels"][0] + 1) % 10
    elif case == "range":
        values["noisy_labels"][0] = 10
    elif case == "length":
        values["sample_index"] = values["sample_index"][:-1]
    else:
        values["sample_index"] = values["sample_index"].astype(float)
    np.savez_compressed(kde_artifact, **values)
    with pytest.raises(ValueError):
        EBOMLCCIFAR10DataModule(
            membership_cache_path=str(kde_artifact), selection_mode="saved"
        ).setup()


@pytest.mark.parametrize(
    "options",
    [
        {"clean_fraction": 0},
        {"validation_fraction": 1},
        {"clean_fraction": 0.8, "validation_fraction": 0.3},
        {"batch_size": 0},
        {"selection_mode": "invalid"},
        {"flip_percent": 120},
        {"noise_rate": 0.5, "flip_percent": 30},
    ],
)
def test_invalid_options(kde_artifact: Path, options: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        EBOMLCCIFAR10DataModule(membership_cache_path=str(kde_artifact), **options)


def test_too_small_class(kde_artifact: Path) -> None:
    with pytest.raises(ValueError):
        EBOMLCCIFAR10DataModule(
            membership_cache_path=str(kde_artifact),
            selection_mode="saved",
            clean_fraction=0.49,
            validation_fraction=0.49,
        ).setup()


def test_training_and_clean_test_report(kde_artifact: Path, tmp_path: Path) -> None:
    seed_everything(42, workers=True)
    torch.set_num_threads(1)
    dm = EBOMLCCIFAR10DataModule(
        membership_cache_path=str(kde_artifact),
        membership_cache_dir=str(tmp_path / "cache"),
        selection_mode="entropy_rank",
        flip_percent=70.0,
        batch_size=8,
    )
    model = EBOMLCLitModule(
        TinyImageClassifier(width=4),
        LabelCorrectionNetwork(3072, 10, embedding_dim=4, hidden_dim=8, dropout=0),
        optimizer=partial(EBOMLC, lr=0.01),
    )
    checkpoint = ModelCheckpoint(
        dirpath=tmp_path / "checkpoints", monitor="val/acc", mode="max", save_last=True
    )
    report = ArtifactTrainingReport(str(tmp_path))
    trainer = Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        callbacks=[checkpoint, EBOMLCLogger(10, tmp_path / "correction"), report],
        logger=CSVLogger(tmp_path, name="csv"),
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(model, datamodule=dm)
    trainer.test(model, datamodule=dm, ckpt_path="best")
    metadata = json.loads((tmp_path / "data_manifest.json").read_text())
    result = json.loads((tmp_path / "test_results.json").read_text())
    summary = json.loads((tmp_path / "training_summary.json").read_text())
    assert summary["completed_epochs"] == 2
    assert summary["best_checkpoint"] == result["checkpoint"]
    assert metadata["noisy_training_samples"] == 40 and result["samples"] == 20
    assert metadata["selection_mode"] == "entropy_rank"
    assert metadata["flip_percent_requested"] == pytest.approx(70.0)
    with np.load(tmp_path / "test_predictions.npz") as predictions:
        assert result["accuracy"] == np.mean(
            predictions["clean_labels"] == predictions["predicted_labels"]
        )
        np.testing.assert_array_equal(predictions["clean_labels"], NativeCIFAR(False).targets)
    assert sum(map(sum, result["confusion_counts"])) == 20
    assert (tmp_path / "split_indices.npz").exists()
    assert len((tmp_path / "epoch_progress.jsonl").read_text().splitlines()) == 2
    recovery = torch.load(tmp_path / "latest.ckpt", map_location="cpu", weights_only=False)
    assert recovery["epoch"] == 1
    status = json.loads((tmp_path / "run_status.json").read_text())
    assert status["status"] == "complete" and status["completed_epochs"] == 2
    with pytest.raises(ValueError, match="complete official"):
        report.test_labels = [torch.tensor([0])]
        report.test_predictions = [torch.tensor([0])]
        report.on_test_end(trainer, model)

    resumed_report = ArtifactTrainingReport(str(tmp_path))
    resumed_trainer = Trainer(
        max_epochs=3,
        accelerator="cpu",
        devices=1,
        callbacks=[
            ModelCheckpoint(dirpath=tmp_path / "checkpoints", monitor="val/acc", mode="max"),
            resumed_report,
        ],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    resumed_trainer.fit(model, datamodule=dm, ckpt_path=tmp_path / "latest.ckpt")
    assert resumed_trainer.current_epoch == 3
    assert json.loads((tmp_path / "data_manifest.json").read_text())["resumed_after_epoch"] == 2
    assert len((tmp_path / "epoch_progress.jsonl").read_text().splitlines()) == 3
    resumed_report.on_exception(resumed_trainer, model, RuntimeError("diagnostic failure"))
    status = json.loads((tmp_path / "run_status.json").read_text())
    assert status["status"] == "failed" and status["error"] == "diagnostic failure"


def test_hydra_experiment(
    kde_artifact: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train",
            overrides=[
                "experiment=ebomlc_mesh",
                "data.selection_mode=entropy_rank",
                "data.noise_rate=null",
                "data.flip_percent=50",
            ],
        )
    cfg.data.membership_cache_path = str(kde_artifact)
    cfg.data.membership_cache_dir = str(tmp_path / "cache")
    dm = instantiate(cfg.data)
    dm.setup()
    assert dm.metadata["selection_mode"] == "entropy_rank"
    assert dm.metadata["flip_percent_requested"] == pytest.approx(50.0)
    assert cfg.trainer.min_epochs == cfg.trainer.max_epochs == 50
    assert cfg.callbacks.early_stopping is None
    assert cfg.callbacks.model_checkpoint.monitor == "val/acc"
    assert isinstance(instantiate(cfg.model), EBOMLCLitModule)
