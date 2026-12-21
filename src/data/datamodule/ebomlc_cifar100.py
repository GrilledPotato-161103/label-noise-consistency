"""Standardized CIFAR-100 EBOMLC and frozen-feature datamodules.

Mirrors `EBOMLCCIFAR10DataModule` and `FrozenFeatureCIFAR10DataModule` without modifying
any existing EBOMLC core files (`ebomlc_module.py`, `ebomlc.py`, `label_correction.py`,
`frozen_resnet.py`, `frozen_features.py`).

Supports:
- Official 50,000 train / 10,000 test separation (test set strictly untouched).
- Disjoint, class-stratified splits across all 100 fine classes:
  - `clean_fraction` (default 0.02 = 1,000 clean anchors = 10/class),
  - `validation_fraction` (default 0.10 = 5,000 val = 50/class),
  - noisy training split (44,000 = 440/class).
- Two encoder-agnostic noise regimes out of the box (no KDE pretraining required):
  1. `noise_type="symmetric"`: uniform flip to any of the other 99 fine classes.
  2. `noise_type="superclass"`: realistic semantic flip strictly within the same
     official CIFAR-100 coarse superclass (20 superclasses x 5 fine classes each).
- Resumable memmap 512-dim FP32 frozen feature caching (`FrozenFeatureCIFAR100DataModule`),
  duck-type compatible with existing `FrozenFeatureCacheCallback`.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from lightning import LightningDataModule
from lightning.pytorch.utilities.combined_loader import CombinedLoader
from torch import Tensor
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision.datasets import CIFAR100

from src.data.components.label_noise.mesh import resolve_flip_rate
from src.models.components.checkpoint_frozen_resnet import DATASET_STATS
from src.models.components.frozen_resnet import FrozenResNet18Classifier

CIFAR100_MEAN, CIFAR100_STD = DATASET_STATS["cifar100"]
CIFAR100NoiseType = Literal["symmetric", "superclass"]

# Official CIFAR-100 fine-class (0..99) -> coarse-superclass (0..19) mapping.
# Reference: Krizhevsky (2009), "Learning Multiple Layers of Features from Tiny Images".
CIFAR100_FINE_TO_COARSE: tuple[int, ...] = (
    4, 1, 14, 8, 0, 6, 7, 7, 18, 3,
    3, 14, 9, 18, 7, 11, 3, 9, 7, 11,
    6, 11, 5, 10, 7, 6, 13, 15, 3, 15,
    0, 11, 1, 10, 12, 14, 16, 9, 11, 5,
    5, 19, 8, 8, 15, 13, 14, 17, 18, 10,
    16, 4, 17, 4, 2, 0, 17, 4, 18, 17,
    10, 3, 2, 12, 12, 16, 12, 1, 9, 19,
    2, 10, 0, 1, 16, 12, 9, 13, 15, 13,
    16, 19, 2, 4, 6, 19, 5, 5, 8, 19,
    18, 1, 2, 15, 6, 0, 17, 8, 14, 13,
)


def normalize_cifar100_images(data: np.ndarray[Any, Any]) -> Tensor:
    """Convert uint8 `(N, 32, 32, 3)` CIFAR-100 images to channel-normalized float32 `(N, 3, 32, 32)`."""
    tensor = torch.from_numpy(np.asarray(data)).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(CIFAR100_MEAN, dtype=torch.float32)[None, :, None, None]
    std = torch.tensor(CIFAR100_STD, dtype=torch.float32)[None, :, None, None]
    return (tensor - mean) / std


def build_cifar100_noisy_labels(
    clean_labels: np.ndarray[Any, Any],
    *,
    noise_type: CIFAR100NoiseType = "symmetric",
    noise_rate: float | None = None,
    flip_percent: float | None = None,
    noise_seed: int = 42,
) -> tuple[np.ndarray[Any, Any], dict[str, Any]]:
    """Generate deterministic symmetric or coarse-superclass noisy labels for CIFAR-100."""
    rate = resolve_flip_rate(noise_rate=noise_rate, flip_percent=flip_percent)
    clean = np.asarray(clean_labels, dtype=np.int64)
    size = len(clean)
    observed = clean.copy()
    flip_count = round(size * rate)

    rng = np.random.default_rng(noise_seed)
    if flip_count > 0:
        selected = rng.choice(size, size=flip_count, replace=False)
        if noise_type == "symmetric":
            offsets = rng.integers(1, 100, size=flip_count)
            observed[selected] = (clean[selected] + offsets) % 100
        elif noise_type == "superclass":
            groups: dict[int, list[int]] = {}
            for fine_idx, coarse_idx in enumerate(CIFAR100_FINE_TO_COARSE):
                groups.setdefault(coarse_idx, []).append(fine_idx)
            for idx in selected:
                y = int(clean[idx])
                siblings = [c for c in groups[CIFAR100_FINE_TO_COARSE[y]] if c != y]
                observed[idx] = int(siblings[int(rng.integers(0, len(siblings)))])
        else:
            raise ValueError(f"Unknown noise_type={noise_type!r}; use 'symmetric' or 'superclass'.")

    actual_rate = float(np.mean(observed != clean))
    info = {
        "noise_type": noise_type,
        "requested_noise_rate": float(rate),
        "actual_noise_rate": actual_rate,
        "flipped_samples": int(np.sum(observed != clean)),
        "noise_seed": int(noise_seed),
    }
    return observed, info


class EBOMLCCIFAR100DataModule(LightningDataModule):
    """Standardized CIFAR-100 EBOMLC datamodule with disjoint stratified splits and RNG persistence."""

    def __init__(
        self,
        data_dir: str = "data",
        batch_size: int = 128,
        clean_fraction: float = 0.02,
        validation_fraction: float = 0.1,
        seed: int = 42,
        noise_seed: int | None = None,
        noise_type: CIFAR100NoiseType = "symmetric",
        noise_rate: float | None = None,
        flip_percent: float | None = 40.0,
    ) -> None:
        super().__init__()
        if not 0 < clean_fraction < 1 or not 0 < validation_fraction < 1:
            raise ValueError("clean_fraction and validation_fraction must be in (0, 1).")
        if clean_fraction + validation_fraction >= 1 or batch_size < 1:
            raise ValueError("Fractions must leave noisy training samples and batch_size >= 1.")
        if noise_type not in ("symmetric", "superclass"):
            raise ValueError("noise_type must be 'symmetric' or 'superclass'.")
        resolve_flip_rate(noise_rate=noise_rate, flip_percent=flip_percent)

        self.save_hyperparameters(logger=False)
        self.noisy_train: Subset[Any] | None = None
        self.clean_train: Subset[Any] | None = None
        self.validation: Subset[Any] | None = None
        self.test_data: TensorDataset | None = None
        self.split_indices: dict[str, np.ndarray[Any, Any]] = {}
        self.observed_labels: np.ndarray[Any, Any] | None = None
        self.metadata: dict[str, Any] = {}
        self._noisy_generator = torch.Generator().manual_seed(int(seed) + 1)
        self._clean_generator = torch.Generator().manual_seed(int(seed) + 2)

    @property
    def num_classes(self) -> int:
        return 100

    def prepare_data(self) -> None:
        CIFAR100(root=self.hparams["data_dir"], train=True, download=True)
        CIFAR100(root=self.hparams["data_dir"], train=False, download=True)

    def _stratified_splits(self, clean_labels: np.ndarray[Any, Any]) -> dict[str, np.ndarray[Any, Any]]:
        rng = np.random.default_rng(int(self.hparams["seed"]))
        clean_fraction = float(self.hparams["clean_fraction"])
        val_fraction = float(self.hparams["validation_fraction"])
        anchors: list[np.ndarray[Any, Any]] = []
        validations: list[np.ndarray[Any, Any]] = []
        trainings: list[np.ndarray[Any, Any]] = []

        for class_idx in range(100):
            pool = np.flatnonzero(clean_labels == class_idx)
            rng.shuffle(pool)
            n_anchor = max(1, round(len(pool) * clean_fraction))
            n_val = max(1, round(len(pool) * val_fraction))
            if n_anchor + n_val >= len(pool):
                raise ValueError(f"Not enough samples in class {class_idx} for disjoint splits.")
            anchors.append(pool[:n_anchor])
            validations.append(pool[n_anchor : n_anchor + n_val])
            trainings.append(pool[n_anchor + n_val :])

        return {
            "clean_anchor_indices": np.sort(np.concatenate(anchors)),
            "validation_indices": np.sort(np.concatenate(validations)),
            "noisy_training_indices": np.sort(np.concatenate(trainings)),
        }

    def setup(self, stage: str | None = None) -> None:
        if self.noisy_train is not None and self.test_data is not None:
            return
        train_raw = CIFAR100(root=self.hparams["data_dir"], train=True, download=False)
        test_raw = CIFAR100(root=self.hparams["data_dir"], train=False, download=False)

        train_images = normalize_cifar100_images(train_raw.data)
        test_images = normalize_cifar100_images(test_raw.data)
        clean_np = np.asarray(train_raw.targets, dtype=np.int64)
        test_labels = torch.tensor(test_raw.targets, dtype=torch.long)

        noise_seed = int(
            self.hparams["seed"] if self.hparams["noise_seed"] is None else self.hparams["noise_seed"]
        )
        observed_np, noise_info = build_cifar100_noisy_labels(
            clean_np,
            noise_type=cast(CIFAR100NoiseType, self.hparams["noise_type"]),
            noise_rate=self.hparams["noise_rate"],
            flip_percent=self.hparams["flip_percent"],
            noise_seed=noise_seed,
        )
        self.observed_labels = observed_np
        self.split_indices = self._stratified_splits(clean_np)

        clean_t = torch.from_numpy(clean_np).long()
        observed_t = torch.from_numpy(observed_np).long()
        noisy_idx = self.split_indices["noisy_training_indices"].tolist()
        anchor_idx = self.split_indices["clean_anchor_indices"].tolist()
        val_idx = self.split_indices["validation_indices"].tolist()

        self.noisy_train = Subset(TensorDataset(train_images, observed_t, clean_t), noisy_idx)
        self.clean_train = Subset(TensorDataset(train_images, clean_t), anchor_idx)
        self.validation = Subset(
            TensorDataset(train_images, clean_t, observed_t, torch.arange(len(train_images))),
            val_idx,
        )
        self.test_data = TensorDataset(test_images, test_labels)
        self.metadata = {
            "dataset": "cifar100",
            "num_classes": 100,
            "class_names": list(train_raw.classes),
            "clean_anchors": len(anchor_idx),
            "validation_samples": len(val_idx),
            "noisy_training_samples": len(noisy_idx),
            "test_samples": len(test_images),
            "noisy_training_flip_rate": float(
                np.mean(observed_np[self.split_indices["noisy_training_indices"]] != clean_np[self.split_indices["noisy_training_indices"]])
            ),
            **noise_info,
        }

    def train_dataloader(self) -> CombinedLoader:
        if self.clean_train is None or self.noisy_train is None:
            raise RuntimeError("Call setup('fit') before requesting train_dataloader.")
        batch_size = int(self.hparams["batch_size"])
        noisy_loader = DataLoader(
            self.noisy_train, batch_size=batch_size, shuffle=True, generator=self._noisy_generator
        )
        clean_loader = DataLoader(
            self.clean_train, batch_size=batch_size, shuffle=True, generator=self._clean_generator
        )
        return CombinedLoader({"noisy": noisy_loader, "clean": clean_loader}, mode="max_size_cycle")

    def val_dataloader(self) -> DataLoader[Any]:
        if self.validation is None:
            raise RuntimeError("Call setup('fit') before requesting val_dataloader.")
        return DataLoader(self.validation, batch_size=int(self.hparams["batch_size"]), shuffle=False)

    def test_dataloader(self) -> DataLoader[Any]:
        if self.test_data is None:
            raise RuntimeError("Call setup('test') before requesting test_dataloader.")
        return DataLoader(self.test_data, batch_size=int(self.hparams["batch_size"]), shuffle=False)

    def state_dict(self) -> dict[str, Any]:
        return {
            "noisy_generator_state": self._noisy_generator.get_state(),
            "clean_generator_state": self._clean_generator.get_state(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if "noisy_generator_state" in state_dict:
            self._noisy_generator.set_state(state_dict["noisy_generator_state"])
        if "clean_generator_state" in state_dict:
            self._clean_generator.set_state(state_dict["clean_generator_state"])


class FrozenFeatureCIFAR100DataModule(EBOMLCCIFAR100DataModule):
    """Resumable 512-dim frozen feature caching for CIFAR-100 EBOMLC (duck-typed to FrozenFeatureCacheCallback)."""

    def __init__(
        self,
        cache_dir: str,
        data_dir: str = "data",
        batch_size: int = 128,
        clean_fraction: float = 0.02,
        validation_fraction: float = 0.1,
        seed: int = 42,
        noise_seed: int | None = None,
        noise_type: CIFAR100NoiseType = "symmetric",
        noise_rate: float | None = None,
        flip_percent: float | None = 40.0,
        extraction_batch_size: int = 64,
    ) -> None:
        super().__init__(
            data_dir=data_dir,
            batch_size=batch_size,
            clean_fraction=clean_fraction,
            validation_fraction=validation_fraction,
            seed=seed,
            noise_seed=noise_seed,
            noise_type=noise_type,
            noise_rate=noise_rate,
            flip_percent=flip_percent,
        )
        if extraction_batch_size < 1:
            raise ValueError("extraction_batch_size must be positive.")
        self.cache_dir = Path(cache_dir)
        self.extraction_batch_size = extraction_batch_size
        self.train_images: Tensor | None = None
        self.train_features: Tensor | None = None
        self.features_cached = False

    def cam_images(self, indices: Tensor) -> Tensor:
        """Retrieve the original normalized CIFAR-100 images at native training indices."""
        if self.train_images is None:
            raise RuntimeError("Cache setup must run before requesting CAM images.")
        return self.train_images[indices.cpu().long()]

    def cache_features(self, net: FrozenResNet18Classifier, output_dir: Path) -> None:
        """Extract frozen 512-dim CIFAR-100 features once into a SHA-256 keyed memmap."""
        if self.features_cached:
            return
        if self.noisy_train is None or self.test_data is None:
            raise RuntimeError("Call setup before caching features.")
        if any(param.requires_grad for param in net.backbone.parameters()):
            raise ValueError("Feature caching requires a fully frozen backbone.")

        source = cast(TensorDataset, self.noisy_train.dataset)
        images, observed, clean = source.tensors
        test_images, test_labels = self.test_data.tensors
        self.train_images = images
        identity = {
            "version": 1,
            "dataset": "cifar100",
            "encoder_sha256": net.feature_signature(),
            "train_images_sha256": hashlib.sha256(images.numpy().tobytes()).hexdigest(),
            "test_images_sha256": hashlib.sha256(test_images.numpy().tobytes()).hexdigest(),
            "train_samples": len(images),
            "test_samples": len(test_images),
            "feature_dim": net.feature_dim,
            "torch_version": str(torch.__version__),
            "extraction_device": str(next(net.parameters()).device),
        }
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        array_path = self.cache_dir / f"{key}.npy"
        progress_path = self.cache_dir / f"{key}.json"
        total = len(images) + len(test_images)
        completed = 0

        if array_path.exists() and progress_path.exists():
            previous = json.loads(progress_path.read_text(encoding="utf-8"))
            if previous["identity"] != identity:
                raise ValueError("Frozen feature cache identity mismatch.")
            completed = int(previous["completed_samples"])

        array = np.lib.format.open_memmap(
            array_path,
            mode="r+" if completed else "w+",
            dtype="float32",
            shape=(total, net.feature_dim),
        )
        if array.shape != (total, net.feature_dim) or not 0 <= completed <= total:
            raise ValueError("Invalid feature cache shape or progress.")

        def progress() -> None:
            report = {"identity": identity, "completed_samples": completed, "total_samples": total}
            pending = progress_path.with_suffix(".pending.json")
            pending.write_text(json.dumps(report, indent=2), encoding="utf-8")
            pending.replace(progress_path)
            (output_dir / "preparation_status.json").write_text(
                json.dumps(
                    {
                        "status": "features_ready" if completed == total else "extracting_features",
                        "pid": os.getpid(),
                        **report,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        progress()
        device = next(net.parameters()).device
        with torch.inference_mode():
            for values, offset in ((images, 0), (test_images, len(images))):
                start = max(0, completed - offset)
                for position in range(start, len(values), self.extraction_batch_size):
                    stop = min(position + self.extraction_batch_size, len(values))
                    batch = values[position:stop].to(device)
                    batch_features = net.extract_features(batch).cpu().numpy()
                    if not np.isfinite(batch_features).all():
                        raise ValueError("Frozen backbone produced nonfinite features.")
                    array[offset + position : offset + stop] = batch_features
                    array.flush()
                    completed = offset + stop
                    progress()
                    if completed % (self.extraction_batch_size * 20) == 0 or completed == total:
                        print(f"CIFAR100 FEATURE CACHE {completed}/{total}", flush=True)

        features = torch.from_numpy(np.load(array_path, mmap_mode="c"))
        training = self.split_indices["noisy_training_indices"].tolist()
        anchors = self.split_indices["clean_anchor_indices"].tolist()
        validation = self.split_indices["validation_indices"].tolist()
        train_features = features[: len(images)]
        self.train_features = train_features
        self.noisy_train = Subset(TensorDataset(train_features, observed, clean), training)
        self.clean_train = Subset(TensorDataset(train_features, clean), anchors)
        self.validation = Subset(
            TensorDataset(train_features, clean, observed, torch.arange(len(images))), validation
        )
        self.test_data = TensorDataset(features[len(images) :], test_labels)
        self.features_cached = True
        self.metadata.update(
            {
                "frozen_feature_cache": str(array_path.resolve()),
                "frozen_feature_identity": identity,
                "backbone_parameters_frozen": True,
                "batchnorm_statistics_frozen": True,
                "preprocessing": repr(net.preprocess),
                "strict_fp32_convolutions": net.strict_fp32,
            }
        )
