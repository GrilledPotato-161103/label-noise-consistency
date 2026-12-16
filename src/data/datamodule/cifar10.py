"""Standardized Lightning datamodule for CIFAR-10 preserving official train/test separation."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from lightning import LightningDataModule
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import transforms

from src.data.components.datasets.cifar10 import (
    CIFAR10Dataset,
    TransformedCIFAR10Dataset,
)

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def normalize_cifar10_images(data: np.ndarray[Any, Any]) -> Tensor:
    """Convert uint8 NHWC CIFAR-10 images to contiguous CIFAR-normalized NCHW float32 tensors."""
    images = torch.from_numpy(np.asarray(data).copy()).permute(0, 3, 1, 2).float().div_(255.0)
    mean = images.new_tensor(CIFAR10_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(CIFAR10_STD).view(1, 3, 1, 1)
    return images.sub_(mean).div_(std).contiguous()


class CIFAR10DataModule(LightningDataModule):
    """Load, split, and normalize CIFAR-10 while keeping the official test split untouched.

    The official training set (50,000 images) is split deterministically into
    disjoint training and validation subsets (stratified by class by default).
    The official test set (10,000 images) is never mixed into training or
    validation splits.
    """

    def __init__(
        self,
        data_dir: str = "data/",
        val_fraction: float = 0.1,
        train_val_split: tuple[int, int] | None = None,
        stratified: bool = True,
        seed: int = 42,
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
    ) -> None:
        """Initialize a standardized CIFAR-10 datamodule.

        Args:
            data_dir: Directory containing the CIFAR-10 files.
            val_fraction: Fraction of official training samples reserved for validation
                when ``train_val_split`` is None.
            train_val_split: Optional explicit ``(train_size, val_size)`` summing to the
                official training split length.
            stratified: Whether to stratify the train/validation split by class label.
            seed: Random seed for reproducible train/validation splitting.
            batch_size: Global batch size, divided evenly between devices.
            num_workers: Number of data loader worker processes.
            pin_memory: Whether data loaders should pin memory.
        """
        super().__init__()
        if batch_size < 1 or num_workers < 0:
            raise ValueError("batch_size must be positive and num_workers nonnegative.")
        if train_val_split is None and not 0.0 < val_fraction < 1.0:
            raise ValueError("val_fraction must be strictly between 0 and 1.")
        if train_val_split is not None and (
            len(train_val_split) != 2 or min(train_val_split) < 1
        ):
            raise ValueError("train_val_split must contain two positive integers.")
        self.save_hyperparameters(logger=False)

        self.transforms = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
            ]
        )

        self.data_train: Dataset[tuple[Tensor, int]] | None = None
        self.data_val: Dataset[tuple[Tensor, int]] | None = None
        self.data_test: Dataset[tuple[Tensor, int]] | None = None
        self.split_indices: dict[str, np.ndarray[Any, Any]] = {}
        self.batch_size_per_device = batch_size

    @property
    def num_classes(self) -> int:
        """Return the number of CIFAR-10 classes."""
        return 10

    def prepare_data(self) -> None:
        """Download both official splits without assigning process-local state."""
        CIFAR10Dataset(self.hparams["data_dir"], train=True, download=True)
        CIFAR10Dataset(self.hparams["data_dir"], train=False, download=True)

    def _partition_train_indices(self, targets: np.ndarray[Any, Any]) -> tuple[list[int], list[int]]:
        """Split official training indices into disjoint train and validation subsets."""
        size = len(targets)
        explicit = self.hparams["train_val_split"]
        if explicit is not None:
            train_size, val_size = int(explicit[0]), int(explicit[1])
            if train_size + val_size != size:
                raise ValueError(
                    f"Sum of input lengths ({train_size + val_size}) does not equal "
                    f"the official training split length ({size})."
                )
        else:
            val_size = max(1, round(size * float(self.hparams["val_fraction"])))
            train_size = size - val_size
            if train_size < 1:
                raise ValueError("val_fraction leaves no training samples.")

        rng = np.random.default_rng(int(self.hparams["seed"]))
        if self.hparams["stratified"] and explicit is None:
            train_indices: list[int] = []
            val_indices: list[int] = []
            for label in np.unique(targets):
                group = rng.permutation(np.flatnonzero(targets == label))
                n_val = max(1, round(len(group) * float(self.hparams["val_fraction"])))
                if n_val >= len(group):
                    raise ValueError("Each class must retain both train and validation samples.")
                val_indices.extend(group[:n_val].tolist())
                train_indices.extend(group[n_val:].tolist())
            return train_indices, val_indices

        perm = rng.permutation(size)
        return perm[:train_size].tolist(), perm[train_size : train_size + val_size].tolist()

    def setup(self, stage: str | None = None) -> None:
        """Create reproducible official splits once and configure per-device batch size."""
        if self.trainer is not None:
            if self.hparams["batch_size"] % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams['batch_size']}) is not divisible by the "
                    f"number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams["batch_size"] // self.trainer.world_size

        if self.data_train is None and self.data_val is None and self.data_test is None:
            trainset = CIFAR10Dataset(self.hparams["data_dir"], train=True)
            testset = CIFAR10Dataset(self.hparams["data_dir"], train=False)
            raw_targets = getattr(trainset.dataset, "targets", None)
            if raw_targets is not None and len(raw_targets) == len(trainset):
                targets = np.asarray(raw_targets, dtype=np.int64)
            else:
                targets = np.asarray(
                    [trainset[index][1] for index in range(len(trainset))], dtype=np.int64
                )
            train_idx, val_idx = self._partition_train_indices(targets)
            self.split_indices = {
                "train_indices": np.asarray(train_idx, dtype=np.int64),
                "validation_indices": np.asarray(val_idx, dtype=np.int64),
            }
            self.data_train = TransformedCIFAR10Dataset(
                Subset(trainset, train_idx), self.transforms
            )
            self.data_val = TransformedCIFAR10Dataset(Subset(trainset, val_idx), self.transforms)
            self.data_test = TransformedCIFAR10Dataset(testset, self.transforms)

    def train_dataloader(self) -> DataLoader[Any]:
        """Return a shuffled training data loader."""
        if self.data_train is None:
            raise RuntimeError("Call setup() before requesting the training dataloader.")
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams["num_workers"],
            pin_memory=self.hparams["pin_memory"],
            shuffle=True,
        )

    def val_dataloader(self) -> DataLoader[Any]:
        """Return an unshuffled validation data loader."""
        if self.data_val is None:
            raise RuntimeError("Call setup() before requesting the validation dataloader.")
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams["num_workers"],
            pin_memory=self.hparams["pin_memory"],
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        """Return an unshuffled official test data loader."""
        if self.data_test is None:
            raise RuntimeError("Call setup() before requesting the test dataloader.")
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams["num_workers"],
            pin_memory=self.hparams["pin_memory"],
            shuffle=False,
        )

    def teardown(self, stage: str | None = None) -> None:
        """Run the cleanup hook; no external resources need releasing."""

    def state_dict(self) -> dict[Any, Any]:
        """Return checkpoint state; deterministic splits need no additional state."""
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore checkpoint state; setup recreates the deterministic splits."""


if __name__ == "__main__":
    _ = CIFAR10DataModule()
