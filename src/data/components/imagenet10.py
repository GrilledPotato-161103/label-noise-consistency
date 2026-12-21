"""Canonical Original ImageNet-10 (Chang et al., ICCV 2017) metadata and dataset loader.

Original ImageNet-10 consists of 10 ILSVRC-2012 WordNet synsets (1,300 train + 50 val
images per class = 13,000 train / 500 val total). It creates a natural stratification
when transferred to CIFAR-10:
- 7 semantically overlapping CIFAR-10 classes: airplane, automobile, bird, cat, dog, ship, truck
- 3 non-overlapping CIFAR-10 control classes: deer, frog, horse
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import Dataset, Subset
from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import default_loader


@dataclass(frozen=True)
class ImageNet10ClassSpec:
    """Metadata for one canonical ImageNet-10 synset."""

    index: int
    synset: str
    name: str
    cifar10_overlap: str | None


ORIGINAL_IMAGENET10_CLASSES: tuple[ImageNet10ClassSpec, ...] = (
    ImageNet10ClassSpec(0, "n02056570", "king_penguin", "bird"),
    ImageNet10ClassSpec(1, "n02085936", "maltese_dog", "dog"),
    ImageNet10ClassSpec(2, "n02128757", "snow_leopard", "cat"),
    ImageNet10ClassSpec(3, "n02690373", "airliner", "airplane"),
    ImageNet10ClassSpec(4, "n02692877", "airship", "airplane"),
    ImageNet10ClassSpec(5, "n03095699", "container_ship", "ship"),
    ImageNet10ClassSpec(6, "n04254680", "soccer_ball", None),
    ImageNet10ClassSpec(7, "n04285008", "sports_car", "automobile"),
    ImageNet10ClassSpec(8, "n04467665", "trailer_truck", "truck"),
    ImageNet10ClassSpec(9, "n07747607", "orange", None),
)

ORIGINAL_IMAGENET10_SYNSETS: tuple[str, ...] = tuple(
    spec.synset for spec in ORIGINAL_IMAGENET10_CLASSES
)
SYNSET_TO_INDEX: dict[str, int] = {
    spec.synset: spec.index for spec in ORIGINAL_IMAGENET10_CLASSES
}
SYNSET_TO_NAME: dict[str, str] = {spec.synset: spec.name for spec in ORIGINAL_IMAGENET10_CLASSES}

CIFAR10_CLASS_NAMES: tuple[str, ...] = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "dog",
    "deer",
    "frog",
    "horse",
    "ship",
    "truck",
)
# Official CIFAR-10 integer label order:
# 0:airplane, 1:automobile, 2:bird, 3:cat, 4:deer, 5:dog, 6:frog, 7:horse, 8:ship, 9:truck
CIFAR10_OFFICIAL_NAMES: tuple[str, ...] = (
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
)
CIFAR10_OVERLAPPING_CLASSES: tuple[str, ...] = tuple(
    sorted({spec.cifar10_overlap for spec in ORIGINAL_IMAGENET10_CLASSES if spec.cifar10_overlap})
)
CIFAR10_NON_OVERLAPPING_CLASSES: tuple[str, ...] = tuple(
    name for name in CIFAR10_OFFICIAL_NAMES if name not in CIFAR10_OVERLAPPING_CLASSES
)
CIFAR10_OVERLAPPING_INDICES: tuple[int, ...] = tuple(
    idx for idx, name in enumerate(CIFAR10_OFFICIAL_NAMES) if name in CIFAR10_OVERLAPPING_CLASSES
)
CIFAR10_NON_OVERLAPPING_INDICES: tuple[int, ...] = tuple(
    idx
    for idx, name in enumerate(CIFAR10_OFFICIAL_NAMES)
    if name in CIFAR10_NON_OVERLAPPING_CLASSES
)


class SynsetFilteredImageFolder(Dataset[tuple[Any, int]]):
    """ImageFolder restricted strictly to the 10 canonical ImageNet-10 synsets.

    Works on either a dedicated ImageNet-10 folder (10 subdirectories) or a full
    ILSVRC-2012 ImageNet-1k split (1,000 subdirectories) without copying files.
    Labels are always mapped deterministically to `0..9` via `SYNSET_TO_INDEX`.
    """

    def __init__(
        self,
        root: str | Path,
        transform: Any = None,
        synsets: tuple[str, ...] = ORIGINAL_IMAGENET10_SYNSETS,
    ) -> None:
        self.root = Path(root)
        self.transform = transform
        self.synsets = tuple(synsets)
        self.class_to_idx = {synset: idx for idx, synset in enumerate(self.synsets)}
        self.loader = default_loader

        if not self.root.is_dir():
            raise FileNotFoundError(f"ImageNet-10 directory not found: {self.root}")

        missing = [synset for synset in self.synsets if not (self.root / synset).is_dir()]
        if missing:
            raise ValueError(
                f"Directory {self.root} is missing required ImageNet-10 synset folders: {missing}"
            )

        samples: list[tuple[str, int]] = []
        valid_exts = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}
        for synset in self.synsets:
            class_idx = self.class_to_idx[synset]
            class_dir = self.root / synset
            class_files = sorted(
                path
                for path in class_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in valid_exts
            )
            if not class_files:
                raise ValueError(f"No valid image files found in synset folder: {class_dir}")
            samples.extend((str(path), class_idx) for path in class_files)

        self.samples = samples
        self.targets = [label for _, label in samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        path, target = self.samples[index]
        image = self.loader(path)
        if self.transform is not None:
            image = self.transform(image)
        return image, target


def _stratified_train_val_indices(
    targets: list[int],
    val_per_class: int,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Split indices into disjoint stratified train/val sets with fixed RNG seed."""
    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(targets):
        by_class[int(label)].append(idx)

    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    for label in sorted(by_class):
        pool = np.array(by_class[label], dtype=np.int64)
        if len(pool) <= val_per_class:
            raise ValueError(
                f"Class {label} has only {len(pool)} images; cannot hold out {val_per_class} for val."
            )
        rng.shuffle(pool)
        val_indices.extend(pool[:val_per_class].tolist())
        train_indices.extend(pool[val_per_class:].tolist())
    return train_indices, val_indices


def load_imagenet10_datasets(
    data_dir: str | Path,
    train_transform: Any,
    val_transform: Any,
    *,
    val_per_class: int = 50,
    split_seed: int = 42,
    strict_synsets: bool = True,
) -> tuple[Dataset[tuple[Any, int]], Dataset[tuple[Any, int]], dict[str, Any]]:
    """Load train and validation splits for original ImageNet-10.

    Supported directory layouts under `data_dir`:
    1. Explicit `train/` and `val/` (or `test/`) subdirectories containing the 10
       canonical synset folders (also works directly on a full ILSVRC-2012 root).
    2. Single flat directory containing the 10 canonical synset folders, split
       deterministically into stratified train + `val_per_class` validation sets.

    Args:
        data_dir: Root path of ImageNet-10 or full ImageNet-1k.
        train_transform: Transform applied to training images.
        val_transform: Transform applied to validation images.
        val_per_class: Held-out images per class when no explicit `val/` split exists.
        split_seed: RNG seed for deterministic stratified split when `val/` is absent.
        strict_synsets: Require the exact 10 canonical Chang et al. (2017) synset names.

    Returns:
        Tuple `(train_dataset, val_dataset, metadata)`.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"ImageNet-10 root directory does not exist: {root}")

    train_dir = root / "train"
    val_dir = root / "val" if (root / "val").is_dir() else root / "test"

    if train_dir.is_dir() and val_dir.is_dir():
        if strict_synsets:
            train_ds: SynsetFilteredImageFolder | ImageFolder = SynsetFilteredImageFolder(
                train_dir, transform=train_transform
            )
            val_ds: SynsetFilteredImageFolder | ImageFolder = SynsetFilteredImageFolder(
                val_dir, transform=val_transform
            )
        else:
            raw_train_folder = ImageFolder(str(train_dir), transform=train_transform)
            raw_val_folder = ImageFolder(str(val_dir), transform=val_transform)
            if len(raw_train_folder.classes) != 10 or len(raw_val_folder.classes) != 10:
                raise ValueError(
                    f"Expected 10 classes in train/val folders, got "
                    f"{len(raw_train_folder.classes)} and {len(raw_val_folder.classes)}."
                )
            train_ds = raw_train_folder
            val_ds = raw_val_folder
        metadata = {
            "layout": "explicit_train_val",
            "train_dir": str(train_dir.resolve()),
            "val_dir": str(val_dir.resolve()),
            "strict_synsets": strict_synsets,
            "synsets": list(ORIGINAL_IMAGENET10_SYNSETS) if strict_synsets else None,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
        }
        return train_ds, val_ds, metadata

    if strict_synsets:
        syn_train = SynsetFilteredImageFolder(root, transform=train_transform)
        syn_val = SynsetFilteredImageFolder(root, transform=val_transform)
        full_train_view: Dataset[tuple[Any, int]] = syn_train
        full_val_view: Dataset[tuple[Any, int]] = syn_val
        targets = syn_train.targets
    else:
        raw_train = ImageFolder(str(root), transform=train_transform)
        raw_val = ImageFolder(str(root), transform=val_transform)
        if len(raw_train.classes) != 10:
            raise ValueError(f"Expected 10 classes in {root}, got {len(raw_train.classes)}.")
        full_train_view = raw_train
        full_val_view = raw_val
        targets = raw_train.targets

    train_idx, val_idx = _stratified_train_val_indices(
        targets, val_per_class=val_per_class, seed=split_seed
    )
    train_subset: Subset[tuple[Any, int]] = Subset(full_train_view, train_idx)
    val_subset: Subset[tuple[Any, int]] = Subset(full_val_view, val_idx)
    metadata = {
        "layout": "stratified_single_folder",
        "root_dir": str(root.resolve()),
        "strict_synsets": strict_synsets,
        "synsets": list(ORIGINAL_IMAGENET10_SYNSETS) if strict_synsets else None,
        "val_per_class": val_per_class,
        "split_seed": split_seed,
        "train_samples": len(train_subset),
        "val_samples": len(val_subset),
    }
    return train_subset, val_subset, metadata
