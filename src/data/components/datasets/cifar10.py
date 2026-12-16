"""CIFAR10 datasets with separate loading and transformation steps."""

from collections.abc import Callable, Sized
from pathlib import Path
from typing import cast

from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10


class CIFAR10Dataset(Dataset[tuple[Image.Image, int]]):
    """Load CIFAR10 samples as RGB PIL images and integer class labels."""

    def __init__(
        self, data_dir: str | Path = "data/", train: bool = True, download: bool = False
    ) -> None:
        """Initialize the dataset.

        Args:
            data_dir: Directory containing the CIFAR10 files.
            train: Whether to load the official training set.
            download: Whether to download missing files.
        """
        self.dataset = CIFAR10(root=str(data_dir), train=train, download=download)
        
    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[Image.Image, int]:
        """Return an untransformed image and its label."""
        image, target = self.dataset[index]
        return image, int(target)


class TransformedCIFAR10Dataset(Dataset[tuple[Tensor, int]]):
    """Apply transforms to a CIFAR10 dataset or a subset of its samples."""

    def __init__(
        self,
        dataset: Dataset[tuple[Image.Image, int]],
        transform: Callable[[Image.Image], Tensor],
        target_transform: Callable[[int], int] | None = None,
    ) -> None:
        """Initialize a transform wrapper without changing the underlying dataset.

        Args:
            dataset: Raw dataset, concatenated dataset, or subset to transform.
            transform: Image transform producing a tensor.
            target_transform: Optional transform applied to each class label.
        """
        self.dataset = dataset
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self) -> int:
        """Return the number of samples in the wrapped dataset."""
        return len(cast(Sized, self.dataset))

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        """Return a transformed image and its optionally transformed label."""
        image, target = self.dataset[index]
        if self.target_transform is not None:
            target = self.target_transform(target)
        return self.transform(image), target
