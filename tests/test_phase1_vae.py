"""Offline checks for VAE gradients, dataset separation, and artifact round trips."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize
from hydra.utils import instantiate
from lightning import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from PIL import Image

from src.data.datamodule.phase1 import Phase1CIFARDataModule
from src.models.components.cluster_vae import (
    CIFARClusterVAE,
    fisher_clustering,
    imq_mmd,
)
from src.models.phase1_module import Phase1VAELitModule
from src.utils.latent_statistics import classwise_statistics
from src.utils.loggers.latent_analysis import LatentAnalysisCallback

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
SYNTHETIC_MAPPING = {f"fine_{name}": name for name in CLASS_NAMES}


class TinyCIFAR:
    """Balanced deterministic PIL images; fine names are synthetic, not a proposed mapping."""

    def __init__(self, train: bool, cifar100: bool = False) -> None:
        self.classes = [f"fine_{name}" for name in CLASS_NAMES] if cifar100 else CLASS_NAMES
        self.targets = list(range(10)) * (4 if train else 2)
        self.offset = 100 if cifar100 else (0 if train else 50)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[Image.Image, int]:
        rng = np.random.default_rng(index + self.offset)
        return (
            Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)),
            self.targets[index],
        )


@pytest.fixture
def mock_cifar(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace disk-backed datasets only; all transforms and training remain real."""
    monkeypatch.setattr(
        "src.data.datamodule.phase1.CIFAR10", lambda root, train, download: TinyCIFAR(train)
    )
    monkeypatch.setattr(
        "src.data.datamodule.phase1.CIFAR100", lambda root, train, download: TinyCIFAR(train, True)
    )


def test_official_split_and_mapping(mock_cifar: None) -> None:
    """Every training sample is retained; the mapped evaluation subset is balanced and stable."""
    dm = Phase1CIFARDataModule(
        include_cifar100=True,
        cifar100_category_mapping=SYNTHETIC_MAPPING,
        cifar100_fraction=0.5,
        download=False,
    )
    dm.setup("fit")
    assert dm.data_train is not None and dm.data_val is not None and dm.data_ood is not None
    assert len(dm.data_train) == 40 and len(dm.data_val) == 20 and len(dm.data_ood) == 10
    assert dm.data_train.dataset.offset != dm.data_val.dataset.offset
    assert sorted(item["label"].item() for item in dm.data_ood) == list(range(10))
    other = Phase1CIFARDataModule(
        include_cifar100=True,
        cifar100_category_mapping=SYNTHETIC_MAPPING,
        cifar100_fraction=0.5,
        download=False,
    )
    other.setup("test")
    assert other.data_ood is not None
    assert dm.data_ood.indices == other.data_ood.indices
    assert len(dm.latent_train_dataloader().dataset) == 40
    assert len(dm.test_dataloader()) == 2
    dm.setup("test")
    assert len(dm.data_train) == 40


def test_mapping_does_not_invent_categories(mock_cifar: None) -> None:
    """Missing, unknown, and incomplete semantic mappings fail visibly."""
    with pytest.raises(ValueError, match="Supply data.cifar100_category_mapping"):
        Phase1CIFARDataModule(include_cifar100=True)
    for mapping in ({"imaginary": "cat"}, {"fine_cat": "cat", "fine_dog": "dog"}):
        dm = Phase1CIFARDataModule(
            include_cifar100=True, cifar100_category_mapping=mapping, download=False
        )
        with pytest.raises(ValueError):
            dm.setup()
    dm = Phase1CIFARDataModule(download=False)
    dm.setup()
    assert len(dm.test_dataloader()) == 1
    assert "cifar100_test" not in dm.artifact_metadata()
    assert dm.data_ood is None
    assert dm.hparams["cifar100_category_mapping"] is None


def test_partial_mapping_preserves_fine_annotations(mock_cifar: None) -> None:
    """Native IDs and mapped category IDs remain distinct, and tiny fractions fail."""
    dm = Phase1CIFARDataModule(
        include_cifar100=True,
        cifar100_category_mapping={"fine_cat": "cat", "fine_dog": "dog"},
        require_all_categories=False,
        download=False,
    )
    dm.setup()
    assert dm.data_ood is not None
    assert dm.data_ood.class_names == ["cat", "dog"]
    example = dm.data_ood[0]
    assert example["original_label"].item() == 3
    assert example["label"].item() == 0
    dm = Phase1CIFARDataModule(
        include_cifar100=True,
        cifar100_category_mapping=SYNTHETIC_MAPPING,
        cifar100_fraction=0.01,
        download=False,
    )
    with pytest.raises(ValueError, match="zero samples"):
        dm.setup()
    with pytest.raises(RuntimeError, match="setup"):
        Phase1CIFARDataModule(include_cifar100=False).train_dataloader()


def test_cifar100_exact_duplicates_are_excluded(
    mock_cifar: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exact cross-domain duplicate is removed before category balancing."""

    class DuplicateCIFAR(TinyCIFAR):
        def __getitem__(self, index: int) -> tuple[Image.Image, int]:
            if index == 0:
                return TinyCIFAR(train=True)[0][0], self.targets[index]
            return super().__getitem__(index)

    monkeypatch.setattr(
        "src.data.datamodule.phase1.CIFAR100",
        lambda root, train, download: DuplicateCIFAR(train, True),
    )
    dm = Phase1CIFARDataModule(
        include_cifar100=True, cifar100_category_mapping=SYNTHETIC_MAPPING, download=False
    )
    dm.setup()
    assert dm.data_ood is not None
    assert 0 not in dm.data_ood.indices
    assert len(dm.data_ood) == 10  # smallest category has one remaining sample
    assert dm.artifact_metadata()["excluded_cifar100_exact_duplicates"] == 1


@pytest.mark.parametrize(
    "options", [{"batch_size": 0}, {"num_workers": -1}, {"cifar100_fraction": 0}]
)
def test_invalid_data_settings(options: dict[str, int]) -> None:
    """Invalid sampling options fail before any download."""
    with pytest.raises(ValueError):
        Phase1CIFARDataModule(include_cifar100=False, **options)


@pytest.mark.parametrize(
    "options",
    [
        {"variant": "factorvae"},
        {"num_classes": 100},
        {"info_alpha": 2},
        {"beta": -1},
        {"learning_rate": 0},
    ],
)
def test_invalid_model_settings(options: dict[str, object]) -> None:
    """Unsupported objectives and invalid regularization settings are rejected."""
    with pytest.raises(ValueError):
        Phase1VAELitModule(**options)


def test_cifar100_labels_are_diagnostic() -> None:
    """Native fine labels outside [0,10) cannot enter a CIFAR-10 cross entropy."""
    model = Phase1VAELitModule(latent_dim=4, base_channels=4).eval()
    batch = {
        "image": torch.rand(2, 3, 32, 32),
        "label": torch.tensor([98, 99]),
        "original_label": torch.tensor([98, 99]),
        "sample_index": torch.arange(2),
    }
    with torch.inference_mode():
        result = model.test_step(batch, 0, dataloader_idx=1)
    assert result["label"].tolist() == [98, 99]
    assert result["mu"].shape == (2, 4)


@pytest.mark.parametrize("variant", ["infovae", "fisher_vae", "beta_vae"])
def test_vae_gradients_and_deterministic_encoding(variant: str) -> None:
    """Each objective differentiates through encoder, decoder, and label head."""
    torch.manual_seed(3)
    model = Phase1VAELitModule(variant=variant, latent_dim=4, base_channels=4)
    images = torch.rand(6, 3, 32, 32)
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    losses = model.objective(images, labels)
    assert all(value.isfinite() for value in losses.values())
    losses["loss"].backward()
    for parameter in (
        model.vae.mu.weight,
        model.vae.decoder_input.weight,
        model.classifier.weight,
    ):
        assert (
            parameter.grad is not None
            and parameter.grad.isfinite().all()
            and parameter.grad.abs().sum() > 0
        )
    model.eval()
    first, mu, logvar, latent = model(images)
    torch.testing.assert_close(first, model(images)[0])
    torch.testing.assert_close(latent, mu)
    assert first.shape == images.shape and logvar.shape == (6, 4)


def test_clustering_and_mmd_geometry() -> None:
    """Tight separated classes improve the criterion and equal empirical measures have zero MMD."""
    labels = torch.tensor([0, 0, 1, 1])
    separated = torch.tensor([[-3.0, 0], [-3.1, 0], [3.0, 0], [3.1, 0]])
    mixed = separated[torch.tensor([0, 2, 1, 3])]
    assert fisher_clustering(separated, labels) < fisher_clustering(mixed, labels)
    assert fisher_clustering(separated, torch.zeros(4, dtype=torch.long)) == 0
    torch.testing.assert_close(imq_mmd(separated, separated), torch.tensor(0.0))
    assert imq_mmd(separated, separated + 20) > 0
    assert imq_mmd(separated[:1], separated[:1]).isfinite()
    with pytest.raises(ValueError):
        imq_mmd(separated, separated[:1])
    with pytest.raises(ValueError):
        CIFARClusterVAE(latent_dim=1)


def test_aggregate_posterior_and_fisher() -> None:
    """Posterior variance is included, Fisher is symmetric, and singular clouds remain finite."""
    mu = np.array([[0, 0], [0, 0], [3, 0], [3, 0]], dtype=np.float64)
    labels = np.array([0, 0, 1, 1])
    stats = classwise_statistics(mu, np.zeros_like(mu), labels, 3, shrinkage=0, ridge=0.001)
    np.testing.assert_allclose(stats["posterior_covariance"][0], np.eye(2))
    np.testing.assert_allclose(stats["mean_covariance"], 0)
    assert stats["fisher"][0, 1] == pytest.approx(9 / 1.001)
    np.testing.assert_allclose(stats["fisher"], stats["fisher"].T)
    assert stats["impurity"][0, 1] < 1 and stats["impurity"][0, 0] == 1
    assert stats["counts"].tolist() == [2, 2, 0]
    assert not stats["valid_pairs"][0, 2]
    with pytest.raises(ValueError):
        classwise_statistics(mu, np.zeros_like(mu), labels + 10, 3)
    with pytest.raises(ValueError):
        classwise_statistics(mu * np.nan, np.zeros_like(mu), labels, 3)


def test_config_instantiation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both research variants compose under the repository's normal Hydra entry point."""
    monkeypatch.setenv("PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))
    for variant in ("phase1_infovae", "phase1_fvae"):
        with initialize(version_base="1.3", config_path="../configs"):
            cfg = compose(
                config_name="train",
                overrides=["experiment=phase1", f"model={variant}"],
            )
        model = instantiate(cfg.model)
        dm = instantiate(cfg.data)
        assert isinstance(model, Phase1VAELitModule)
        assert isinstance(dm, Phase1CIFARDataModule)
        assert dm.hparams["include_cifar100"] is False
        assert dm.hparams["cifar100_category_mapping"] is None
        assert cfg.callbacks.model_checkpoint.monitor == "train/loss"


def test_lightning_artifacts_and_stage2(
    mock_cifar: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise fitting, callback statistics, checkpoint reload, real t-SNE, and stage two."""
    torch.set_num_threads(2)
    dm = Phase1CIFARDataModule(
        batch_size=10,
        include_cifar100=True,
        cifar100_category_mapping=SYNTHETIC_MAPPING,
        download=False,
    )
    model = Phase1VAELitModule(latent_dim=4, base_channels=4)
    analysis = LatentAnalysisCallback(
        tmp_path, every_n_epochs=1, tsne_max_points=24, tsne_max_iter=300
    )
    checkpoint = ModelCheckpoint(
        dirpath=tmp_path / "checkpoints", monitor="train/loss", save_last=True
    )
    trainer = Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        callbacks=[checkpoint, analysis],
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        default_root_dir=tmp_path,
    )
    trainer.fit(model, datamodule=dm)
    trainer.test(model, datamodule=dm, ckpt_path="best")
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    for domain, expected in (("cifar10_train", 40), ("cifar10_test", 20), ("cifar100_test", 20)):
        directory = tmp_path / "latents" / domain
        with np.load(directory / "point_cloud.npz") as cloud:
            assert len(cloud["mu"]) == expected
            assert len(np.unique(cloud["sample_index"])) == expected
            assert cloud["mu"].shape == cloud["logvar"].shape
            assert "original_class_name" in cloud
        assert manifest[domain]["complete"]
        assert (directory / "pairwise_fisher.csv").exists()
    assert (tmp_path / "validation" / "epoch_0000" / "statistics.json").exists()
    assert (tmp_path / "visualizations" / "test_joint_tsne.png").stat().st_size > 1000
    with np.load(tmp_path / "visualizations" / "test_joint_tsne.npz") as plot:
        assert len(plot["xy"]) == 24
        assert plot["xyz"].shape == (24, 3)
        np.testing.assert_array_equal(plot["embedding"], plot["xyz"])
        assert len(np.unique(plot["domain"])) == 2
    projection_dir = tmp_path / "visualizations"
    assert (projection_dir / "test_joint_tsne.json").exists()
    assert (
        (projection_dir / "test_joint_tsne.csv").read_text().splitlines()[0].startswith("x,y,z,")
    )
    restored = Phase1VAELitModule.load_from_checkpoint(tmp_path / "weights" / "evaluated.ckpt")
    for key, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor.cpu(), restored.state_dict()[key].cpu())

    # Explicit checkpoint evaluation through the shared entry point previously
    # ignored ckpt_path when train=false. Check exported weights, not just loss.
    from src.train import train

    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train", overrides=["experiment=phase1"])
    cfg.paths.root_dir = str(Path(__file__).resolve().parents[1])
    cfg.paths.output_dir = str(tmp_path / "reload")
    cfg.data.download = False
    cfg.data.batch_size = 10
    cfg.model.latent_dim = 4
    cfg.model.base_channels = 4
    cfg.callbacks.latent_analysis.tsne_max_iter = 300
    cfg.callbacks.latent_analysis.tsne_max_points = 24
    cfg.callbacks.latent_analysis.export_train_latents = False
    cfg.trainer.accelerator = "cpu"
    cfg.logger = None
    cfg.train = False
    cfg.ckpt_path = str(tmp_path / "weights" / "evaluated.ckpt")
    _, objects = train(cfg)
    assert not (tmp_path / "reload" / "latents" / "cifar10_train").exists()
    assert (tmp_path / "reload" / "latents" / "cifar10_test" / "point_cloud.npz").exists()
    for key, tensor in restored.state_dict().items():
        torch.testing.assert_close(tensor.cpu(), objects["model"].state_dict()[key].cpu())
