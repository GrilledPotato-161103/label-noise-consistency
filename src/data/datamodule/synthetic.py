"""Small, download-free image datasets for exercising training integrations."""

from typing import Any, cast

from lightning import LightningDataModule
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import FakeData
from torchvision.transforms import ToTensor


class SyntheticImageDataModule(LightningDataModule):
    """Generate disjoint FakeData images for finite-loss smoke tests, not benchmarks."""

    def __init__(
        self,
        num_classes: int = 10,
        image_size: tuple[int, int, int] = (3, 32, 32),
        train_size: int = 64,
        val_size: int = 16,
        test_size: int = 16,
        batch_size: int = 8,
    ) -> None:
        """Store sizes and a standard classification loader configuration."""
        super().__init__()
        if min(train_size, val_size, test_size, batch_size) < 1 or num_classes < 2:
            raise ValueError("Dataset sizes must be positive and num_classes at least two.")
        self.num_classes = num_classes
        self.image_size = tuple(image_size)
        self.sizes = (train_size, val_size, test_size)
        self.batch_size = batch_size
        self.data_train: Dataset[tuple[Tensor, int]] | None = None
        self.data_val: Dataset[tuple[Tensor, int]] | None = None
        self.data_test: Dataset[tuple[Tensor, int]] | None = None

    def setup(self, stage: str | None = None) -> None:
        """Create deterministic train, validation, and test images with distinct offsets."""
        if self.data_train is not None:
            return
        datasets = []
        offset = 0
        for size in self.sizes:
            dataset = FakeData(
                size=size,
                image_size=self.image_size,
                num_classes=self.num_classes,
                transform=ToTensor(),
                random_offset=offset,
            )
            datasets.append(cast(Dataset[tuple[Tensor, int]], dataset))
            offset += size
        self.data_train, self.data_val, self.data_test = datasets

    def _loader(
        self, dataset: Dataset[tuple[Tensor, int]] | None, shuffle: bool
    ) -> DataLoader[Any]:
        """Build a loader only after setup has assigned the relevant split."""
        if dataset is None:
            raise RuntimeError("Call setup() before requesting a data loader.")
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, num_workers=0)

    def train_dataloader(self) -> DataLoader[Any]:
        """Return shuffled synthetic training examples."""
        return self._loader(self.data_train, True)

    def val_dataloader(self) -> DataLoader[Any]:
        """Return synthetic clean validation examples."""
        return self._loader(self.data_val, False)

    def test_dataloader(self) -> DataLoader[Any]:
        """Return synthetic clean test examples."""
        return self._loader(self.data_test, False)
