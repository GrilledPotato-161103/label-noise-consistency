"""Offline checks for standardized CIFAR-10 loading, official train/test separation, and Lightning."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
import torch
from PIL import Image
from torch.utils.data import RandomSampler, SequentialSampler, Subset
from torchvision.transforms import ToTensor

from src.data.components.datasets.cifar10 import (
    CIFAR10Dataset,
    TransformedCIFAR10Dataset,
)
from src.data.datamodule.cifar10 import CIFAR10DataModule


@pytest.fixture
def cifar10_source(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Replace file loading with small datasets containing real PIL images."""

    def load_dataset(root: str, train: bool, download: bool) -> MagicMock:
        dataset = MagicMock()
        size = 20 if train else 6
        dataset.targets = [index % 10 for index in range(size)]
        dataset.__len__.return_value = size
        dataset.__getitem__.side_effect = lambda index: (
            Image.new("RGB", (32, 32), color=(50, 100, 150)),
            index % 10,
        )
        return dataset

    source = Mock(side_effect=load_dataset)
    monkeypatch.setattr("src.data.components.datasets.cifar10.CIFAR10", source)
    return source


@pytest.mark.parametrize("train, size", [(True, 20), (False, 6)])
def test_raw_dataset(cifar10_source: Mock, tmp_path: Path, train: bool, size: int) -> None:
    """Loading preserves RGB PIL images and forwards download options."""
    dataset = CIFAR10Dataset(tmp_path, train=train, download=True)
    cifar10_source.assert_called_once_with(root=str(tmp_path), train=train, download=True)
    assert len(dataset) == size
    image, target = dataset[3]
    assert isinstance(image, Image.Image)
    assert image.mode == "RGB"
    assert image.size == (32, 32)
    assert target == 3


@pytest.mark.parametrize("transform_target", [False, True])
def test_transformed_dataset(cifar10_source: Mock, transform_target: bool) -> None:
    """Transforms apply lazily to subsets without changing raw samples."""
    raw = CIFAR10Dataset()
    subset = Subset(raw, [3, 1])
    target_transform = (lambda target: target + 1) if transform_target else None
    dataset = TransformedCIFAR10Dataset(subset, ToTensor(), target_transform)
    assert len(dataset) == 2
    image, target = dataset[0]
    assert image.shape == (3, 32, 32)
    assert image.dtype == torch.float32
    torch.testing.assert_close(image[:, 0, 0], torch.tensor([50, 100, 150]) / 255)
    assert target == (4 if transform_target else 3)
    assert isinstance(raw[3][0], Image.Image)
    assert raw[3][1] == 3


def test_prepare_data(cifar10_source: Mock, tmp_path: Path) -> None:
    """Preparation downloads both official splits without setting dataset state."""
    dm = CIFAR10DataModule(data_dir=str(tmp_path))
    assert dm.hparams.val_fraction == 0.1
    assert dm.num_classes == 10
    dm.prepare_data()
    assert cifar10_source.call_args_list == [
        call(root=str(tmp_path), train=True, download=True),
        call(root=str(tmp_path), train=False, download=True),
    ]
    assert dm.data_train is dm.data_val is dm.data_test is None


@pytest.mark.parametrize("batch_size", [2, 4])
def test_datamodule_official_test_separation(cifar10_source: Mock, batch_size: int) -> None:
    """Official train splits into disjoint stratified train/val; official test stays untouched."""
    dm = CIFAR10DataModule(val_fraction=0.5, batch_size=batch_size)
    dm.setup("fit")
    splits = (dm.data_train, dm.data_val, dm.data_test)
    assert tuple(len(split) for split in splits) == (10, 10, 6)
    indices = [dm.split_indices["train_indices"].tolist(), dm.split_indices["validation_indices"].tolist()]
    assert sorted(index for split in indices for index in split) == list(range(20))
    assert cifar10_source.call_args_list == [
        call(root="data/", train=True, download=False),
        call(root="data/", train=False, download=False),
    ]

    dm.setup("test")
    assert (dm.data_train, dm.data_val, dm.data_test) == splits
    assert cifar10_source.call_count == 2
    other = CIFAR10DataModule(val_fraction=0.5)
    other.setup()
    assert [
        other.split_indices["train_indices"].tolist(),
        other.split_indices["validation_indices"].tolist(),
    ] == indices

    train_loader = dm.train_dataloader()
    assert isinstance(train_loader.sampler, RandomSampler)
    for loader in (train_loader, dm.val_dataloader(), dm.test_dataloader()):
        images, labels = next(iter(loader))
        assert images.shape == (min(batch_size, len(loader.dataset)), 3, 32, 32)
        assert images.dtype == torch.float32
        assert labels.dtype == torch.int64
        expected = torch.tensor([50, 100, 150]) / 255 - torch.tensor([0.4914, 0.4822, 0.4465])
        expected /= torch.tensor([0.2470, 0.2435, 0.2616])
        torch.testing.assert_close(images[0, :, 0, 0], expected)
    assert isinstance(dm.val_dataloader().sampler, SequentialSampler)
    assert isinstance(dm.test_dataloader().sampler, SequentialSampler)
    assert dm.state_dict() == {}
    dm.load_state_dict({})
    dm.teardown("test")


@pytest.mark.parametrize("batch_size, world_size", [(4, 2), (3, 2)])
def test_distributed_batch_size(cifar10_source: Mock, batch_size: int, world_size: int) -> None:
    """Distributed training divides the batch evenly or reports an invalid size."""
    dm = CIFAR10DataModule(train_val_split=(16, 4), batch_size=batch_size)
    dm.trainer = SimpleNamespace(world_size=world_size)
    if batch_size % world_size:
        with pytest.raises(RuntimeError, match="not divisible"):
            dm.setup()
        assert cifar10_source.call_count == 0
    else:
        dm.setup()
        assert dm.batch_size_per_device == batch_size // world_size
        assert dm.train_dataloader().batch_size == batch_size // world_size


def test_invalid_split(cifar10_source: Mock) -> None:
    """Explicit train/val split lengths must sum to official training set size."""
    dm = CIFAR10DataModule(train_val_split=(10, 3))
    with pytest.raises(ValueError, match="Sum of input lengths"):
        dm.setup()


@pytest.mark.parametrize("loader", ["train_dataloader", "val_dataloader", "test_dataloader"])
def test_dataloader_before_setup(loader: str) -> None:
    """Requesting data before setup reports the missing lifecycle step."""
    dm = CIFAR10DataModule()
    with pytest.raises(RuntimeError, match=r"Call setup\(\)"):
        getattr(dm, loader)()
