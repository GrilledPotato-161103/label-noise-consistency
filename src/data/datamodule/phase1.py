"""Official CIFAR-10 splits and a reproducible, explicitly mapped CIFAR-100 subset."""

from collections.abc import Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lightning import LightningDataModule
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR10, CIFAR100
from torchvision.transforms import ToTensor


class AnnotatedCIFARDataset(Dataset[dict[str, Tensor]]):
    """Keep native sample indices and labels alongside an independent local class index."""

    def __init__(
        self,
        dataset: Any,
        indices: Sequence[int],
        class_ids: Sequence[int],
        category_mapping: Mapping[int, int] | None = None,
        category_names: Sequence[str] | None = None,
    ) -> None:
        """Wrap raw PIL samples using [0, 1] tensors suitable for reconstruction."""
        self.dataset = dataset
        self.indices = list(indices)
        self.class_ids = list(class_ids)
        self.original_class_names = list(dataset.classes)
        self.class_names = (
            list(category_names)
            if category_names is not None
            else [str(dataset.classes[index]) for index in class_ids]
        )
        self.local_labels = (
            dict(category_mapping)
            if category_mapping is not None
            else {native: local for local, native in enumerate(class_ids)}
        )
        self.transform = ToTensor()

    def __len__(self) -> int:
        """Return the selected sample count."""
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        """Return image, local annotation, native annotation, and native split index."""
        native_index = self.indices[index]
        image, target = self.dataset[native_index]
        return {
            "image": self.transform(image),
            "label": torch.tensor(self.local_labels[int(target)], dtype=torch.long),
            "original_label": torch.tensor(int(target), dtype=torch.long),
            "sample_index": torch.tensor(native_index, dtype=torch.long),
        }


class Phase1CIFARDataModule(LightningDataModule):
    """Train and evaluate on the ten official CIFAR-10 classes by default.

    The full official training and test splits stay separate. CIFAR-100 is an
    optional, explicitly enabled extension requiring a supplied category mapping.
    """

    def __init__(
        self,
        data_dir: str = "data/",
        batch_size: int = 128,
        num_workers: int = 0,
        pin_memory: bool = True,
        cifar100_fraction: float = 1.0,
        include_cifar100: bool = False,
        cifar100_category_mapping: Mapping[str, str] | None = None,
        require_all_categories: bool = True,
        seed: int = 42,
        download: bool = True,
    ) -> None:
        """Validate selection parameters before loading either dataset."""
        super().__init__()
        if batch_size < 1 or num_workers < 0 or not 0 < cifar100_fraction <= 1:
            raise ValueError(
                "Positive batch size, nonnegative workers, and fraction in (0, 1] required."
            )
        if include_cifar100 and not cifar100_category_mapping:
            raise ValueError(
                "Supply data.cifar100_category_mapping (CIFAR-100 name -> CIFAR-10 category), or set data.include_cifar100=false. No semantic mapping is assumed."
            )
        self.save_hyperparameters(logger=False)
        self.data_train: AnnotatedCIFARDataset | None = None
        self.data_val: AnnotatedCIFARDataset | None = None
        self.data_ood: AnnotatedCIFARDataset | None = None
        self.excluded_cifar100_duplicates = 0

    def prepare_data(self) -> None:
        """Download only the official splits needed for fitting and testing."""
        if self.hparams["download"]:
            for train in (True, False):
                CIFAR10(self.hparams["data_dir"], train=train, download=True)
            if self.hparams["include_cifar100"]:
                CIFAR100(self.hparams["data_dir"], train=False, download=True)

    def setup(self, stage: str | None = None) -> None:
        """Create official, disjoint splits and a deterministic balanced mapped subset."""
        if self.trainer is not None and self.trainer.world_size != 1:
            raise RuntimeError(
                "Phase-1 latent artifact export currently requires a single device."
            )
        if self.data_train is not None:
            return
        root = str(Path(self.hparams["data_dir"]))
        train = CIFAR10(root, train=True, download=False)
        test = CIFAR10(root, train=False, download=False)
        self.data_train = AnnotatedCIFARDataset(train, range(len(train)), range(10))
        self.data_val = AnnotatedCIFARDataset(test, range(len(test)), range(10))
        if self.hparams["include_cifar100"]:
            ood = CIFAR100(root, train=False, download=False)
            self.data_ood = self._mapped_cifar100(ood, train.classes, [train, test])

    @staticmethod
    def _image_hash(dataset: Any, index: int) -> bytes:
        """Hash native RGB pixels consistently across torchvision and PIL-backed sources."""
        image = dataset.data[index] if hasattr(dataset, "data") else np.asarray(dataset[index][0])
        return sha256(np.asarray(image, dtype=np.uint8).tobytes()).digest()

    def _mapped_cifar100(
        self, dataset: Any, category_names: list[str], references: list[Any]
    ) -> AnnotatedCIFARDataset:
        """Exclude exact CIFAR-10 pixel duplicates, then balance mapped categories."""
        mapping = dict(self.hparams["cifar100_category_mapping"])
        unknown = set(mapping) - set(dataset.classes)
        if unknown or set(mapping.values()) - set(category_names):
            raise ValueError(
                f"Unknown mapping labels: source={sorted(unknown)}, target={sorted(set(mapping.values()) - set(category_names))}"
            )
        mapped_names = [name for name in category_names if name in mapping.values()]
        if self.hparams["require_all_categories"] and mapped_names != category_names:
            raise ValueError(
                f"Mapping must cover all CIFAR-10 categories; missing {sorted(set(category_names) - set(mapped_names))}. Set require_all_categories=false only for an explicitly partial-category evaluation."
            )
        if len(mapped_names) < 2:
            raise ValueError("Mapping must cover at least two target categories.")
        native_to_local = {
            dataset.classes.index(source): mapped_names.index(target)
            for source, target in mapping.items()
        }
        targets = np.asarray(dataset.targets)
        reference_hashes = {
            self._image_hash(reference, index)
            for reference in references
            for index in range(len(reference))
        }
        eligible = np.ones(len(dataset), dtype=bool)
        for index in np.flatnonzero(np.isin(targets, list(native_to_local))):
            if self._image_hash(dataset, int(index)) in reference_hashes:
                eligible[index] = False
        self.excluded_cifar100_duplicates = int((~eligible).sum())
        available = [
            np.flatnonzero(
                np.isin(
                    targets,
                    [native for native, local in native_to_local.items() if local == label],
                )
                & eligible
            )
            for label in range(len(mapped_names))
        ]
        per_category = int(np.floor(min(map(len, available)) * self.hparams["cifar100_fraction"]))
        if per_category < 1:
            raise ValueError("cifar100_fraction selects zero samples per category; increase it.")
        rng = np.random.default_rng(self.hparams["seed"])
        indices = np.sort(
            np.concatenate([rng.choice(group, per_category, replace=False) for group in available])
        )
        return AnnotatedCIFARDataset(
            dataset, indices.tolist(), list(native_to_local), native_to_local, mapped_names
        )

    def _loader(
        self, dataset: AnnotatedCIFARDataset | None, shuffle: bool = False
    ) -> DataLoader[Any]:
        """Build loaders without dropping final batches or changing native indices."""
        if dataset is None:
            raise RuntimeError("Call setup before requesting loaders.")
        return DataLoader(
            dataset,
            batch_size=self.hparams["batch_size"],
            shuffle=shuffle,
            num_workers=self.hparams["num_workers"],
            pin_memory=self.hparams["pin_memory"],
            persistent_workers=self.hparams["num_workers"] > 0,
            generator=torch.Generator().manual_seed(self.hparams["seed"]),
        )

    def train_dataloader(self) -> DataLoader[Any]:
        """Shuffle the full official 50,000-image training set."""
        return self._loader(self.data_train, shuffle=True)

    def val_dataloader(self) -> DataLoader[Any]:
        """Observe the official test split; checkpoint selection uses training loss."""
        return self._loader(self.data_val)

    def test_dataloader(self) -> list[DataLoader[Any]]:
        """Test CIFAR-10 and the independently annotated CIFAR-100 subset."""
        loaders = [self._loader(self.data_val)]
        if self.hparams["include_cifar100"]:
            loaders.append(self._loader(self.data_ood))
        return loaders

    def latent_train_dataloader(self) -> DataLoader[Any]:
        """Export every training latent deterministically using the evaluated weights."""
        return self._loader(self.data_train)

    def artifact_metadata(self) -> dict[str, Any]:
        """Describe class identities, actual balance, and the precise overlap policy."""
        if self.data_train is None or self.data_val is None:
            raise RuntimeError("Call setup before requesting artifact metadata.")
        metadata = {
            "cifar10_train": {
                "class_names": self.data_train.class_names,
                "size": len(self.data_train),
            },
            "cifar10_test": {"class_names": self.data_val.class_names, "size": len(self.data_val)},
            "overlap_policy": "official CIFAR-10 training and test splits kept separate",
            "seed": self.hparams["seed"],
        }
        if self.data_ood is not None:
            metadata[
                "overlap_policy"
            ] = "official CIFAR-10 train/test separation; CIFAR-100 test only; SHA256 native RGB pixel duplicates against CIFAR-10 train and test excluded before balanced sampling; near-duplicates not audited"
            metadata["cifar100_fraction_per_category"] = self.hparams["cifar100_fraction"]
            metadata["excluded_cifar100_exact_duplicates"] = self.excluded_cifar100_duplicates
            metadata["cifar100_test"] = {
                "class_names": self.data_ood.class_names,
                "size": len(self.data_ood),
                "native_class_ids": self.data_ood.class_ids,
                "original_class_names": self.data_ood.original_class_names,
                "category_mapping": dict(self.hparams["cifar100_category_mapping"]),
            }
        return metadata
