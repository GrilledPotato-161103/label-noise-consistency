"""Resumable local feature caching for the fully frozen ResNet-18 experiment."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from lightning import Callback, LightningModule, Trainer
from torch import Tensor, nn
from torch.utils.data import Subset, TensorDataset

from src.data.datamodule.ebomlc import EBOMLCCIFAR10DataModule, EBOMLCSelectionMode
from src.models.components.frozen_resnet import FrozenResNet18Classifier


class FrozenFeatureCIFAR10DataModule(EBOMLCCIFAR10DataModule):
    """Reuse the standardized EBOMLC CIFAR-10 splits and KDE cache with frozen features.

    Validation retains observed artifact labels and native indices for CAM
    diagnostics. Corrector inputs never contain validation ground-truth labels.
    Official test labels remain clean and are used only for final evaluation.
    """

    def __init__(
        self,
        cache_dir: str,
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
        extraction_batch_size: int = 32,
    ) -> None:
        super().__init__(
            membership_cache_path=membership_cache_path,
            artifact_path=artifact_path,
            kde_checkpoint=kde_checkpoint,
            membership_cache_dir=membership_cache_dir,
            data_dir=data_dir,
            batch_size=batch_size,
            clean_fraction=clean_fraction,
            validation_fraction=validation_fraction,
            seed=seed,
            noise_seed=noise_seed,
            selection_mode=selection_mode,
            noise_rate=noise_rate,
            flip_percent=flip_percent,
            temperature=temperature,
            mesh_scale=mesh_scale,
            bandwidth_factor=bandwidth_factor,
            noise_scheme=noise_scheme,
        )
        if extraction_batch_size < 1:
            raise ValueError("extraction_batch_size must be positive.")
        self.cache_dir = Path(cache_dir)
        self.extraction_batch_size = extraction_batch_size
        self.train_images: Tensor | None = None
        self.train_features: Tensor | None = None
        self.features_cached = False

    def cam_images(self, indices: Tensor) -> Tensor:
        """Retrieve the original normalized images at native training indices."""
        if self.train_images is None:
            raise RuntimeError("Cache setup must run before requesting CAM images.")
        return self.train_images[indices.cpu().long()]

    def cache_features(self, net: FrozenResNet18Classifier, output_dir: Path) -> None:
        """Extract once, preserving a flushed mmap and atomic progress on interruption."""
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
                        "status": "features_ready"
                        if completed == total
                        else "extracting_features",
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
                        print(f"RESNET FEATURE CACHE {completed}/{total}", flush=True)
        if not np.isfinite(array).all():
            raise ValueError("Feature cache contains nonfinite values.")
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
                "correction_features": "frozen ImageNet ResNet-18 pooled 512-dimensional features",
                "frozen_feature_cache": str(array_path.resolve()),
                "frozen_feature_identity": identity,
                "backbone_parameters_frozen": True,
                "batchnorm_statistics_frozen": True,
                "preprocessing": repr(net.preprocess),
                "strict_fp32_convolutions": net.strict_fp32,
            }
        )


class FrozenFeatureCacheCallback(Callback):
    """Prepare cached loaders before Lightning constructs iterators or optimizers."""

    def __init__(self, output_dir: str) -> None:
        self.output_dir = Path(output_dir)

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        datamodule = cast(FrozenFeatureCIFAR10DataModule, cast(Any, trainer).datamodule)
        net = cast(FrozenResNet18Classifier, pl_module.net)
        net.to(trainer.strategy.root_device)
        datamodule.cache_features(net, self.output_dir)

    def _verify(self, trainer: Trainer, pl_module: LightningModule, phase: str) -> None:
        datamodule = cast(FrozenFeatureCIFAR10DataModule, cast(Any, trainer).datamodule)
        net = cast(FrozenResNet18Classifier, pl_module.net)
        corrector = cast(nn.Module, pl_module.meta_net)
        expected = datamodule.metadata["frozen_feature_identity"]["encoder_sha256"]
        if (
            any(param.requires_grad for param in net.backbone.parameters())
            or net.feature_signature() != expected
        ):
            raise RuntimeError(
                "The frozen encoder changed or no longer matches the feature cache."
            )
        (self.output_dir / "frozen_backbone.json").write_text(
            json.dumps(
                {
                    "phase": phase,
                    "encoder_sha256": expected,
                    "backbone_unchanged": True,
                    "backbone_trainable_parameters": 0,
                    "classifier_trainable_parameters": sum(
                        param.numel()
                        for param in net.classifier.parameters()
                        if param.requires_grad
                    ),
                    "corrector_trainable_parameters": sum(
                        param.numel() for param in corrector.parameters() if param.requires_grad
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Check cache compatibility after any checkpoint restoration."""
        self._verify(trainer, pl_module, "fit_start")

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Verify actual backbone weights and buffers stayed fixed throughout training."""
        self._verify(trainer, pl_module, "fit_end")
