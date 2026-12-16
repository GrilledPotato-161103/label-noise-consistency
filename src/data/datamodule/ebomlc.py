"""Standardized EBOMLC datamodules with cached KDE class-distribution memberships.

Provides:
- ``EBOMLCDataModule``: generic wrapper around any classification LightningDataModule
  and per-label noise scheme (used for synthetic smoke tests and custom datasets).
- ``EBOMLCCIFAR10DataModule``: standardized CIFAR-10 datamodule enforcing strict
  official train/test separation, stratified disjoint clean-anchor / validation /
  noisy-training splits, reusable KDE class-distribution membership caching,
  selectable flip modes (``random``, ``entropy_rank``, or ``saved``), configurable
  flip percentage, and resumable loader RNG states.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sized
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from lightning import LightningDataModule
from lightning.pytorch.utilities.combined_loader import CombinedLoader
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset, random_split
from torchvision.datasets import CIFAR10

from src.data.components.label_noise import LabelNoisedDataset
from src.data.components.label_noise.mesh import (
    labels_from_likelihoods,
    load_membership_cache,
    membership_cache_key,
    resolve_flip_rate,
    save_membership_cache,
)
from src.data.datamodule.cifar10 import normalize_cifar10_images

EBOMLCSelectionMode = Literal["random", "entropy_rank", "saved"]


class CorrectionDiagnosticsDataset(Dataset[tuple[Tensor, int, int]]):
    """Expose synthetic clean targets for logging without changing noisy training targets."""

    def __init__(self, dataset: LabelNoisedDataset[Tensor, int]) -> None:
        """Wrap a fixed-noise dataset with cached clean targets."""
        self.dataset = dataset

    def __len__(self) -> int:
        """Return the number of noisy training examples."""
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[Tensor, int, int]:
        """Return input, observed noisy target, and diagnostic-only clean target."""
        inputs, noisy_label = self.dataset[index]
        return inputs, noisy_label, self.dataset.clean_labels[index]


class EBOMLCDataModule(LightningDataModule):
    """Adapt a generic classification datamodule to the EBOMLC two-minibatch interface.

    The base module must expose ``data_train`` and ordinary DataLoaders. A seeded
    random fraction of its training split is reserved as clean anchor data. Only
    the remaining training samples are wrapped with LabelNoisedDataset. Validation
    and test loaders are delegated unchanged; they never supply optimizer targets.
    """

    def __init__(
        self,
        datamodule: LightningDataModule,
        noise_scheme: Callable[[int], int],
        clean_fraction: float = 0.02,
        seed: int = 42,
    ) -> None:
        """Store the base module and validate the clean-training fraction."""
        super().__init__()
        if not 0 < clean_fraction < 1:
            raise ValueError("clean_fraction must be strictly between 0 and 1.")
        self.base = datamodule
        self.noise_scheme = noise_scheme
        self.clean_fraction = clean_fraction
        self.seed = seed
        self.clean_train: Subset[tuple[Tensor, int]] | None = None
        self.noisy_train: LabelNoisedDataset[Tensor, int] | None = None

    @property
    def num_classes(self) -> int:
        """Return the base classifier's class count."""
        count = getattr(self.base, "num_classes", None)
        if count is None:
            raise AttributeError("The base datamodule must expose num_classes.")
        return int(count)

    def prepare_data(self) -> None:
        """Delegate downloads to the base datamodule."""
        self.base.prepare_data()

    def setup(self, stage: str | None = None) -> None:
        """Build the base splits and reserve disjoint clean training anchors once."""
        self.base.trainer = self.trainer
        self.base.setup(stage or "fit")
        if stage not in (None, "fit") or self.noisy_train is not None:
            return
        dataset = getattr(self.base, "data_train", None)
        if not isinstance(dataset, Dataset):
            raise TypeError("The base datamodule must expose a map-style data_train Dataset.")
        dataset = cast(Dataset[tuple[Tensor, int]], dataset)
        size = len(cast(Sized, dataset))
        if size < 2:
            raise ValueError("EBOMLC needs at least two training samples.")
        clean_size = max(1, round(size * self.clean_fraction))
        if clean_size >= size:
            raise ValueError("clean_fraction must leave at least one noisy training sample.")
        self.clean_train, noisy = random_split(
            dataset,
            [clean_size, size - clean_size],
            generator=torch.Generator().manual_seed(self.seed),
        )
        self.noisy_train = LabelNoisedDataset(noisy, self.noise_scheme)

    def train_dataloader(self) -> CombinedLoader:
        """Cycle clean anchors while visiting the complete noisy training split."""
        if self.clean_train is None or self.noisy_train is None:
            raise RuntimeError("Call setup('fit') before requesting the training loader.")
        source = self.base.train_dataloader()
        if not isinstance(source, DataLoader) or source.batch_size is None:
            raise TypeError("The base train loader must be a DataLoader with a batch_size.")
        kwargs: dict[str, Any] = {
            "batch_size": source.batch_size,
            "num_workers": source.num_workers,
            "pin_memory": source.pin_memory,
            "shuffle": True,
        }
        noisy_loader = DataLoader(
            CorrectionDiagnosticsDataset(self.noisy_train),
            generator=torch.Generator().manual_seed(self.seed + 1),
            **kwargs,
        )
        clean_loader = DataLoader(
            self.clean_train, generator=torch.Generator().manual_seed(self.seed + 2), **kwargs
        )
        return CombinedLoader(
            {"noisy": noisy_loader, "clean": clean_loader}, mode="max_size_cycle"
        )

    def val_dataloader(self) -> Any:
        """Return clean validation data from the base module."""
        return self.base.val_dataloader()

    def test_dataloader(self) -> Any:
        """Return clean test data from the base module."""
        return self.base.test_dataloader()

    def teardown(self, stage: str | None = None) -> None:
        """Delegate lifecycle cleanup to the base module."""
        self.base.teardown(stage or "fit")


class EBOMLCCIFAR10DataModule(LightningDataModule):
    """Standardized CIFAR-10 EBOMLC datamodule with cached KDE class-distribution memberships.

    Enforces strict separation of the official 10,000-image CIFAR-10 test set and
    creates disjoint, class-stratified clean-anchor, validation, and noisy-training
    subsets strictly from the official 50,000-image training split.

    Noisy labels can be generated from:
    1. Cached per-sample KDE class-distribution memberships (``membership_cache_path``
       or ``artifact_path`` containing ``class_log_likelihood``, or computed once from
       ``kde_checkpoint`` and persisted into ``membership_cache_dir``), with
       ``selection_mode="random"`` or ``selection_mode="entropy_rank"`` and an exact
       flip budget set by ``noise_rate`` (0..1) or ``flip_percent`` (0..100).
    2. Exact pre-saved ``noisy_labels`` from an archive when ``selection_mode="saved"``.
    3. An explicit per-label ``noise_scheme`` callable when no KDE source is supplied.
    """

    def __init__(
        self,
        membership_cache_path: str | None = None,
        artifact_path: str | None = None,
        kde_checkpoint: str | None = None,
        membership_cache_dir: str | None = "data/kde_membership_cache",
        data_dir: str = "data",
        batch_size: int = 128,
        clean_fraction: float = 0.02,
        validation_fraction: float = 0.1,
        seed: int = 42,
        noise_seed: int | None = None,
        selection_mode: EBOMLCSelectionMode = "random",
        noise_rate: float | None = None,
        flip_percent: float | None = None,
        temperature: float = 1.0,
        mesh_scale: float = 1.5,
        bandwidth_factor: float = 1.0,
        noise_scheme: Callable[[int], int] | None = None,
    ) -> None:
        super().__init__()
        if not 0 < clean_fraction < 1 or not 0 < validation_fraction < 1:
            raise ValueError(
                "Clean and validation fractions must be strictly between zero and one."
            )
        if clean_fraction + validation_fraction >= 1 or batch_size < 1:
            raise ValueError(
                "Fractions must leave noisy training data and batch size must be positive."
            )
        if selection_mode not in ("random", "entropy_rank", "saved"):
            raise ValueError("selection_mode must be 'random', 'entropy_rank', or 'saved'.")
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive.")
        if not np.isfinite(mesh_scale) or mesh_scale < 1:
            raise ValueError("mesh_scale must be finite and at least one.")
        if not np.isfinite(bandwidth_factor) or bandwidth_factor <= 0:
            raise ValueError("bandwidth_factor must be finite and positive.")
        if (
            membership_cache_path is not None
            and artifact_path is not None
            and Path(membership_cache_path).resolve() != Path(artifact_path).resolve()
        ):
            raise ValueError(
                "Specify either membership_cache_path or artifact_path, not two different files."
            )
        if noise_rate is not None or flip_percent is not None:
            # Validate early even before setup() is called.
            resolve_flip_rate(noise_rate=noise_rate, flip_percent=flip_percent)

        self.save_hyperparameters(ignore=["noise_scheme"], logger=False)
        self.noise_scheme = noise_scheme
        self.noisy_train: Subset[Any] | None = None
        self.clean_train: Subset[Any] | None = None
        self.validation: Subset[Any] | None = None
        self.test_data: TensorDataset | None = None
        self.split_indices: dict[str, np.ndarray[Any, Any]] = {}
        self.membership_cache: dict[str, np.ndarray[Any, Any]] | None = None
        self.observed_labels: np.ndarray[Any, Any] | None = None
        self.metadata: dict[str, Any] = {}
        self._noisy_generator = torch.Generator().manual_seed(int(seed) + 1)
        self._clean_generator = torch.Generator().manual_seed(int(seed) + 2)

    @property
    def num_classes(self) -> int:
        return 10

    @staticmethod
    def _images(data: np.ndarray[Any, Any]) -> Tensor:
        return normalize_cifar10_images(data)

    def _resolve_source_path(self) -> Path | None:
        raw_path = self.hparams["membership_cache_path"] or self.hparams["artifact_path"]
        return Path(raw_path) if raw_path is not None else None

    def _build_observed_labels(
        self, expected: np.ndarray[Any, Any]
    ) -> tuple[np.ndarray[Any, Any], dict[str, Any]]:
        """Resolve per-sample noisy labels and cache class-distribution memberships."""
        size = len(expected)
        source_path = self._resolve_source_path()
        selection_mode = cast(EBOMLCSelectionMode, self.hparams["selection_mode"])
        temperature = float(self.hparams["temperature"])
        noise_seed = int(
            self.hparams["seed"] if self.hparams["noise_seed"] is None else self.hparams["noise_seed"]
        )
        cache_dir_value = self.hparams["membership_cache_dir"]
        cache_dir = Path(cache_dir_value) if cache_dir_value is not None else None

        # Branch 1: Explicit per-label noise scheme without KDE cache/artifact.
        if (
            source_path is None
            and self.hparams["kde_checkpoint"] is None
            and self.noise_scheme is not None
        ):
            observed = np.asarray([int(self.noise_scheme(int(y))) for y in expected], dtype=np.int64)
            if ((observed < 0) | (observed >= self.num_classes)).any():
                raise ValueError("noise_scheme returned labels outside [0, num_classes).")
            return observed, {
                "noise_source": "noise_scheme",
                "noise_scheme": type(self.noise_scheme).__name__,
                "selection_mode": "scheme",
                "noise_seed": noise_seed,
            }

        # Branch 2: Compute (or reuse) membership cache directly from a Phase-1 VAE checkpoint.
        if source_path is None and self.hparams["kde_checkpoint"] is not None:
            from src.induce_mesh_noise import compute_or_load_membership_cache

            cached, meta, _ = compute_or_load_membership_cache(
                checkpoint=Path(self.hparams["kde_checkpoint"]),
                membership_cache_dir=cache_dir,
                data_dir=Path(self.hparams["data_dir"]),
                mesh_scale=float(self.hparams["mesh_scale"]),
                temperature=temperature,
                bandwidth_factor=float(self.hparams["bandwidth_factor"]),
            )
            if selection_mode == "saved":
                raise ValueError(
                    "selection_mode='saved' requires an archive with saved noisy_labels."
                )
            rate = resolve_flip_rate(
                self.hparams["noise_rate"], self.hparams["flip_percent"], default=0.7
            )
            induced = labels_from_likelihoods(
                cached["class_log_likelihood"],
                expected,
                noise_rate=rate,
                temperature=temperature,
                seed=noise_seed,
                selection_mode=selection_mode,
            )
            self.membership_cache = {
                key: induced[key]
                for key in (
                    "clean_labels",
                    "class_log_likelihood",
                    "soft_labels",
                    "destination_probabilities",
                    "membership_entropy",
                    "membership_entropy_normalized",
                    "entropy_rank",
                )
            }
            self.membership_cache["sample_index"] = np.arange(size, dtype=np.int64)
            cache_file = meta.get("membership_cache_path") or meta.get("cache_path")
            cache_sha = meta.get("membership_cache_sha256") or meta.get("cache_sha256")
            return induced["noisy_labels"], {
                "noise_source": "kde_membership_cache",
                "artifact": cache_file,
                "artifact_sha256": cache_sha,
                "membership_cache_path": cache_file,
                "membership_cache_sha256": cache_sha,
                "membership_cache_reused": bool(meta.get("membership_cache_reused", False)),
                "selection_mode": selection_mode,
                "noise_rate_requested": rate,
                "flip_percent_requested": rate * 100.0,
                "temperature": temperature,
                "noise_seed": noise_seed,
                "mean_membership_entropy_nats": float(induced["membership_entropy"].mean()),
            }

        if source_path is None:
            raise ValueError(
                "Provide membership_cache_path (or artifact_path), kde_checkpoint, or noise_scheme."
            )
        if not source_path.is_file():
            raise FileNotFoundError(source_path)

        with source_path.open("rb") as stream:
            source_digest = hashlib.file_digest(stream, "sha256").hexdigest()

        with np.load(source_path, allow_pickle=False) as archive:
            available = set(archive.files)
            if not {"sample_index", "clean_labels"}.issubset(available):
                raise ValueError(
                    "Archive must contain 'sample_index' and 'clean_labels' aligned to CIFAR-10 train."
                )
            indices = archive["sample_index"]
            clean = archive["clean_labels"]
            if (
                any(
                    array.shape != (size,) or not np.issubdtype(array.dtype, np.integer)
                    for array in (indices, clean)
                )
                or not np.array_equal(np.sort(indices), np.arange(size))
            ):
                raise ValueError(
                    "Artifact must cover every native training index once with valid labels."
                )
            if not np.array_equal(clean, expected[indices]):
                raise ValueError(
                    "Artifact clean labels do not match official training images at sample_index."
                )
            has_likelihoods = "class_log_likelihood" in available
            has_saved_noisy = "noisy_labels" in available
            saved_noisy = archive["noisy_labels"] if has_saved_noisy else None

        # Branch 3: Exact replay of saved noisy_labels.
        if selection_mode == "saved":
            if saved_noisy is None:
                raise ValueError(
                    "selection_mode='saved' requires 'noisy_labels' in the supplied archive."
                )
            if (
                saved_noisy.shape != (size,)
                or not np.issubdtype(saved_noisy.dtype, np.integer)
                or ((saved_noisy < 0) | (saved_noisy >= self.num_classes)).any()
            ):
                raise ValueError("Saved noisy_labels must be valid integer class indices.")
            observed = np.empty(size, dtype=np.int64)
            observed[indices] = saved_noisy
            extra_meta: dict[str, Any] = {}
            if has_likelihoods:
                cached, cache_meta = load_membership_cache(
                    source_path, expected_clean_labels=expected, temperature=temperature
                )
                self.membership_cache = cached
                extra_meta["mean_membership_entropy_nats"] = cache_meta[
                    "mean_membership_entropy_nats"
                ]
                extra_meta["membership_cache_path"] = cache_meta["cache_path"]
                extra_meta["membership_cache_sha256"] = cache_meta["cache_sha256"]
            return observed, {
                "noise_source": "saved_artifact",
                "artifact": str(source_path.resolve()),
                "artifact_sha256": source_digest,
                "selection_mode": "saved",
                "noise_seed": noise_seed,
                **extra_meta,
            }

        # Branch 4: Dynamic KDE membership assignment (random or entropy_rank) from cached likelihoods.
        if not has_likelihoods:
            raise ValueError(
                f"Archive '{source_path}' does not contain 'class_log_likelihood' needed for "
                f"selection_mode={selection_mode!r}. Use selection_mode='saved' or supply a KDE membership cache."
            )

        cached, cache_meta = load_membership_cache(
            source_path, expected_clean_labels=expected, temperature=temperature
        )
        # Persist a lightweight canonical membership cache if requested and source wasn't already in cache_dir.
        persisted_cache_path = cache_meta["cache_path"]
        persisted_cache_sha = cache_meta["cache_sha256"]
        if cache_dir is not None and source_path.resolve().parent != cache_dir.resolve():
            key = membership_cache_key(
                {
                    "schema_version": 1,
                    "source_sha256": source_digest,
                    "samples": size,
                    "temperature": temperature,
                }
            )
            canonical = cache_dir / f"kde_membership_{key}.npz"
            if not canonical.is_file():
                saved_record = save_membership_cache(
                    canonical,
                    cached["sample_index"],
                    cached["clean_labels"],
                    cached["class_log_likelihood"],
                    temperature=temperature,
                    metadata={"source_archive": str(source_path.resolve()), "source_sha256": source_digest},
                )
                persisted_cache_path = saved_record["cache_path"]
                persisted_cache_sha = saved_record["cache_sha256"]
            else:
                _, canonical_meta = load_membership_cache(
                    canonical, expected_clean_labels=expected, temperature=temperature
                )
                persisted_cache_path = canonical_meta["cache_path"]
                persisted_cache_sha = canonical_meta["cache_sha256"]

        rate = resolve_flip_rate(
            self.hparams["noise_rate"], self.hparams["flip_percent"], default=0.7
        )
        induced = labels_from_likelihoods(
            cached["class_log_likelihood"],
            expected,
            noise_rate=rate,
            temperature=temperature,
            seed=noise_seed,
            selection_mode=selection_mode,
        )
        self.membership_cache = {
            "sample_index": cached["sample_index"],
            "clean_labels": induced["clean_labels"],
            "class_log_likelihood": induced["class_log_likelihood"],
            "soft_labels": induced["soft_labels"],
            "destination_probabilities": induced["destination_probabilities"],
            "membership_entropy": induced["membership_entropy"],
            "membership_entropy_normalized": induced["membership_entropy_normalized"],
            "entropy_rank": induced["entropy_rank"],
        }
        corrupted = induced["corrupted"]
        return induced["noisy_labels"], {
            "noise_source": "kde_membership_cache",
            "artifact": str(source_path.resolve()),
            "artifact_sha256": source_digest,
            "membership_cache_path": persisted_cache_path,
            "membership_cache_sha256": persisted_cache_sha,
            "selection_mode": selection_mode,
            "noise_rate_requested": rate,
            "flip_percent_requested": rate * 100.0,
            "temperature": temperature,
            "noise_seed": noise_seed,
            "mean_membership_entropy_nats": float(induced["membership_entropy"].mean()),
            "mean_flipped_entropy_nats": float(induced["membership_entropy"][corrupted].mean())
            if corrupted.any()
            else 0.0,
            "mean_unflipped_entropy_nats": float(induced["membership_entropy"][~corrupted].mean())
            if (~corrupted).any()
            else 0.0,
        }

    def setup(self, stage: str | None = None) -> None:
        """Validate alignment, load/cache memberships, and build disjoint stratified splits."""
        if self.noisy_train is not None:
            return
        raw = CIFAR10(self.hparams["data_dir"], train=True, download=False)
        expected = np.asarray(raw.targets, dtype=np.int64)
        size = len(expected)

        observed, noise_meta = self._build_observed_labels(expected)
        self.observed_labels = observed

        rng = np.random.default_rng(int(self.hparams["seed"]))
        anchors: list[int] = []
        validation: list[int] = []
        training: list[int] = []
        for label in range(self.num_classes):
            group = rng.permutation(np.flatnonzero(expected == label))
            n_clean = max(1, round(len(group) * float(self.hparams["clean_fraction"])))
            n_val = max(1, round(len(group) * float(self.hparams["validation_fraction"])))
            if n_clean + n_val >= len(group):
                raise ValueError(
                    "Each class must retain noisy, clean-anchor and validation samples."
                )
            anchors.extend(group[:n_clean].tolist())
            validation.extend(group[n_clean : n_clean + n_val].tolist())
            training.extend(group[n_clean + n_val :].tolist())

        self.split_indices = {
            "clean_anchor_indices": np.asarray(anchors, dtype=np.int64),
            "validation_indices": np.asarray(validation, dtype=np.int64),
            "noisy_training_indices": np.asarray(training, dtype=np.int64),
        }
        images = self._images(raw.data)
        clean_tensor = torch.from_numpy(expected.copy())
        observed_tensor = torch.from_numpy(observed.copy())
        clean_dataset = TensorDataset(images, clean_tensor)
        self.clean_train = Subset(clean_dataset, anchors)
        self.validation = Subset(
            TensorDataset(images, clean_tensor, observed_tensor, torch.arange(size)),
            validation,
        )
        self.noisy_train = Subset(
            TensorDataset(images, observed_tensor, clean_tensor), training
        )
        test = CIFAR10(self.hparams["data_dir"], train=False, download=False)
        self.test_data = TensorDataset(self._images(test.data), torch.tensor(test.targets))

        self.metadata = {
            **noise_meta,
            "class_names": list(raw.classes),
            "seed": int(self.hparams["seed"]),
            "official_train_samples": size,
            "noisy_training_samples": len(training),
            "clean_anchor_samples": len(anchors),
            "validation_samples": len(validation),
            "official_test_samples": len(test.targets),
            "artifact_noise_rate": float((observed != expected).mean()),
            "noisy_training_noise_rate": float((observed[training] != expected[training]).mean()),
            "validation_noise_rate": float((observed[validation] != expected[validation]).mean()),
            "split_policy": "disjoint stratified training/clean-anchor/validation subsets of official train; official test unchanged",
            "augmentation": "none; cached CIFAR-10 mean/std normalization",
            "noisy_clean_targets": "diagnostics only; not used in optimizer losses",
        }

    def train_dataloader(self) -> CombinedLoader:
        if self.noisy_train is None or self.clean_train is None:
            raise RuntimeError("Call setup before requesting loaders.")
        kwargs: dict[str, Any] = {"batch_size": self.hparams["batch_size"], "shuffle": True}
        noisy = DataLoader(
            self.noisy_train,
            generator=self._noisy_generator,
            **kwargs,
        )
        clean = DataLoader(
            self.clean_train,
            generator=self._clean_generator,
            **kwargs,
        )
        return CombinedLoader({"noisy": noisy, "clean": clean}, mode="max_size_cycle")

    def val_dataloader(self) -> DataLoader[Any]:
        if self.validation is None:
            raise RuntimeError("Call setup before requesting loaders.")
        return DataLoader(self.validation, batch_size=self.hparams["batch_size"])

    def test_dataloader(self) -> DataLoader[Any]:
        if self.test_data is None:
            raise RuntimeError("Call setup before requesting loaders.")
        return DataLoader(self.test_data, batch_size=self.hparams["batch_size"])

    def state_dict(self) -> dict[str, Any]:
        """Persist loader RNG states so resumed runs continue shuffling reproducibly."""
        return {
            "noisy_generator_state": self._noisy_generator.get_state(),
            "clean_generator_state": self._clean_generator.get_state(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore loader RNG states from a checkpoint when present."""
        if "noisy_generator_state" in state_dict:
            self._noisy_generator.set_state(state_dict["noisy_generator_state"])
        if "clean_generator_state" in state_dict:
            self._clean_generator.set_state(state_dict["clean_generator_state"])
