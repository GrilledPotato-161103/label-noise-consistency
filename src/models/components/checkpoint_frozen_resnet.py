"""Frozen ResNet-18 adapter for local trajectory checkpoints and feature transforms.

Designed to plug directly into the existing EBOMLC framework (`EBOMLCLitModule` +
`FrozenFeatureCIFAR10DataModule` / `FrozenFeatureCIFAR100DataModule`) with ZERO edits
to EBOMLC core files:
- Supports both standard ImageNet `224x224` ResNet-18 (`stem="imagenet"`) and native
  CIFAR `32x32` ResNet-18 (`stem="cifar"`, 3x3 stride-1 conv1 + Identity maxpool,
  yielding 4x4 spatial maps at `layer4.1` and 512-dim pooled features).
- Loads a local backbone checkpoint with strict full-key coverage over every
  convolutional parameter and BatchNorm buffer.
- Applies an optional positive scalar homothety (`feature_scale`, e.g. `1 / s_n` for
  train-split Global Per-Coordinate RMS = 1) preserving `Z >= 0`.
- Applies an optional 512x512 linear operator (`projection_path`) + post-projection
  scalar (`post_projection_scale`) for memmap-level causal ablations.
- Hashes stem, preprocessing stats, weights, scales, and projection bytes into
  `feature_signature()` so feature caches isolate automatically.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from torch import Tensor, nn

from src.models.components.frozen_resnet import FrozenResNet18Classifier

StemMode = Literal["imagenet", "cifar"]

DATASET_STATS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}

_PREFIXES_TO_STRIP: tuple[str, ...] = (
    "net.backbone.",
    "model.backbone.",
    "backbone.",
    "encoder.",
    "module.",
)
_IGNORED_HEAD_PREFIXES: tuple[str, ...] = (
    "fc.",
    "classifier.",
    "head.",
    "projector.",
)


def apply_cifar_resnet_stem(backbone: nn.Module) -> nn.Module:
    """Adapt a torchvision ResNet-18 backbone to native 32x32 CIFAR resolution."""
    backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    backbone.maxpool = nn.Identity()
    return backbone


class _CifarNormalizePreprocess(nn.Module):
    """Native 32x32 channel normalization module for CIFAR-stem backbones."""

    mean: Tensor
    std: Tensor

    def __init__(self, dataset_name: str, mean: tuple[float, float, float], std: tuple[float, float, float]) -> None:
        super().__init__()
        self.dataset_name = dataset_name
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32)[None, :, None, None])
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32)[None, :, None, None])

    def forward(self, rgb: Tensor) -> Tensor:
        return (rgb - self.mean) / self.std

    def extra_repr(self) -> str:
        return f"dataset={self.dataset_name!r}, native_size=32"


def compute_per_coordinate_rms(features: Tensor) -> float:
    """Compute scalar per-coordinate RMS `sqrt(mean(Z^2))` in float64.

    Dividing `Z` by this positive scalar yields per-coordinate RMS = 1 (`E[||z||_2^2] = D`),
    preserving `Z >= 0`, NMF cones, Neural Collapse, effective rank, and relative norms.
    """
    if features.ndim != 2 or features.numel() == 0:
        raise ValueError("features must be a nonempty 2D tensor of shape (N, D).")
    rms = float(features.detach().double().square().mean().sqrt().item())
    if not math.isfinite(rms) or rms <= 0.0:
        raise ValueError(f"Invalid feature per-coordinate RMS: {rms!r}.")
    return rms


def _extract_state_dict(payload: Any, state_dict_key: str | None) -> Mapping[str, Tensor]:
    """Unwrap common PyTorch / Lightning checkpoint containers into a raw state_dict."""
    if state_dict_key is not None:
        if not isinstance(payload, Mapping) or state_dict_key not in payload:
            raise KeyError(f"Checkpoint does not contain state_dict_key={state_dict_key!r}.")
        extracted = payload[state_dict_key]
    elif isinstance(payload, Mapping):
        for candidate in ("backbone_state_dict", "state_dict", "model_state_dict", "model"):
            if candidate in payload and isinstance(payload[candidate], Mapping):
                extracted = payload[candidate]
                break
        else:
            extracted = payload
    else:
        raise TypeError(f"Unsupported checkpoint payload type: {type(payload).__name__}.")

    if not isinstance(extracted, Mapping):
        raise TypeError("Extracted state_dict must be a mapping of parameter names to tensors.")
    return cast(Mapping[str, Tensor], extracted)


def normalize_backbone_state_dict(
    raw_state: Mapping[str, Tensor],
    expected_keys: set[str],
) -> dict[str, Tensor]:
    """Strip wrapper prefixes, drop classifier heads, and verify full-key coverage."""
    cleaned: dict[str, Tensor] = {}
    unexpected: list[str] = []

    for raw_key, value in raw_state.items():
        if not isinstance(value, Tensor):
            continue
        key = raw_key
        changed = True
        while changed:
            changed = False
            for prefix in _PREFIXES_TO_STRIP:
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    changed = True
                    break
        if any(key.startswith(head_prefix) for head_prefix in _IGNORED_HEAD_PREFIXES):
            continue
        if key not in expected_keys:
            unexpected.append(raw_key)
            continue
        if key in cleaned:
            raise ValueError(f"Duplicate backbone key after prefix normalization: {key!r}.")
        cleaned[key] = value.detach().cpu()

    missing = sorted(expected_keys - set(cleaned))
    if missing or unexpected:
        raise ValueError(
            "Backbone checkpoint failed strict full-key coverage: "
            f"missing={missing[:8]} (total {len(missing)}), "
            f"unexpected={unexpected[:8]} (total {len(unexpected)})."
        )
    return cleaned


def _load_projection_matrix(path: str | Path, feature_dim: int) -> Tensor:
    """Load a finite FP32 `(feature_dim, feature_dim)` linear transform from `.npy` or `.pt`."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Projection matrix file not found: {file_path}")
    if file_path.suffix.lower() == ".npy":
        matrix = torch.from_numpy(np.load(file_path)).float()
    else:
        loaded = torch.load(file_path, map_location="cpu", weights_only=True)
        if isinstance(loaded, Mapping):
            if "matrix" not in loaded:
                raise KeyError("Projection `.pt` dict must contain key 'matrix'.")
            loaded = loaded["matrix"]
        if not isinstance(loaded, Tensor):
            raise TypeError(f"Projection file must hold a Tensor, got {type(loaded).__name__}.")
        matrix = loaded.detach().cpu().float()

    if matrix.shape != (feature_dim, feature_dim):
        raise ValueError(
            f"Expected projection matrix shape ({feature_dim}, {feature_dim}), got {tuple(matrix.shape)}."
        )
    if not bool(torch.isfinite(matrix).all()):
        raise ValueError("Projection matrix contains nonfinite values.")
    return matrix.contiguous()


class CheckpointFrozenResNet18Classifier(FrozenResNet18Classifier):
    """Frozen ResNet-18 loaded from a local checkpoint with deterministic feature transforms.

    Preserves full compatibility with `FrozenFeatureCIFAR10DataModule`,
    `FrozenFeatureCIFAR100DataModule`, and unmodified `EBOMLCLitModule`:
    - For 4D dataset-normalized RGB inputs `(N, 3, H, W)`, un-normalizes using
      `input_dataset`, applies the backbone's native preprocessing (`stem="cifar"` at
      32x32 normalized with `backbone_dataset`, or `stem="imagenet"` resized to 224x224),
      runs the frozen ResNet-18 under `strict_fp32`, and applies:
      `z -> (z * feature_scale) @ projection_matrix.T * post_projection_scale`.
    - For pre-cached 2D feature inputs `(N, 512)`, returns `inputs` unchanged so cached
      training batches are never double-scaled or double-projected.
    """

    projection_matrix: Tensor | None
    backbone_mean: Tensor
    backbone_std: Tensor

    def __init__(
        self,
        num_classes: int = 10,
        checkpoint_path: str | None = None,
        weights: str | None = None,
        state_dict_key: str | None = None,
        stem: StemMode = "imagenet",
        input_dataset: str = "cifar10",
        backbone_dataset: str | None = None,
        strict_fp32: bool = True,
        feature_scale: float = 1.0,
        projection_path: str | None = None,
        post_projection_scale: float = 1.0,
    ) -> None:
        if checkpoint_path is not None and weights is not None:
            raise ValueError("Specify at most one of `checkpoint_path` or torchvision `weights`.")
        if stem not in ("imagenet", "cifar"):
            raise ValueError(f"stem must be 'imagenet' or 'cifar', got {stem!r}.")
        if stem == "cifar" and weights is not None:
            raise ValueError("stem='cifar' cannot be combined with ImageNet torchvision `weights`.")
        if input_dataset not in DATASET_STATS:
            raise ValueError(
                f"Unknown input_dataset={input_dataset!r}; expected one of {sorted(DATASET_STATS)}."
            )
        resolved_backbone_ds = (
            ("cifar10" if stem == "cifar" else "imagenet")
            if backbone_dataset is None
            else backbone_dataset
        )
        if resolved_backbone_ds not in DATASET_STATS:
            raise ValueError(
                f"Unknown backbone_dataset={resolved_backbone_ds!r}; "
                f"expected one of {sorted(DATASET_STATS)}."
            )
        for name, value in (
            ("feature_scale", feature_scale),
            ("post_projection_scale", post_projection_scale),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and strictly positive, got {value!r}.")

        super().__init__(num_classes=num_classes, weights=weights, strict_fp32=strict_fp32)
        self.stem: StemMode = stem
        self.input_dataset = input_dataset
        self.backbone_dataset = resolved_backbone_ds
        self.checkpoint_path = str(Path(checkpoint_path)) if checkpoint_path is not None else None
        self.state_dict_key = state_dict_key
        self.feature_scale = float(feature_scale)
        self.projection_path = str(Path(projection_path)) if projection_path is not None else None
        self.post_projection_scale = float(post_projection_scale)

        # Update input un-normalization buffers to match the downstream dataset (e.g. cifar100).
        in_mean, in_std = DATASET_STATS[input_dataset]
        self.input_mean.copy_(torch.tensor(in_mean, dtype=torch.float32)[None, :, None, None])
        self.input_std.copy_(torch.tensor(in_std, dtype=torch.float32)[None, :, None, None])

        bb_mean, bb_std = DATASET_STATS[resolved_backbone_ds]
        self.register_buffer(
            "backbone_mean", torch.tensor(bb_mean, dtype=torch.float32)[None, :, None, None]
        )
        self.register_buffer(
            "backbone_std", torch.tensor(bb_std, dtype=torch.float32)[None, :, None, None]
        )

        if stem == "cifar":
            apply_cifar_resnet_stem(self.backbone)
            self.backbone.requires_grad_(False).eval()
            self.preprocess = _CifarNormalizePreprocess(resolved_backbone_ds, bb_mean, bb_std)

        if checkpoint_path is not None:
            ckpt_file = Path(checkpoint_path)
            if not ckpt_file.is_file():
                raise FileNotFoundError(f"Backbone checkpoint not found: {ckpt_file}")
            payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)
            raw_state = _extract_state_dict(payload, state_dict_key)
            expected_keys = set(self.backbone.state_dict().keys())
            cleaned = normalize_backbone_state_dict(raw_state, expected_keys)
            self.backbone.load_state_dict(cleaned, strict=True)
            self.backbone.requires_grad_(False).eval()

        if projection_path is not None:
            matrix = _load_projection_matrix(projection_path, self.feature_dim)
            self.register_buffer("projection_matrix", matrix)
        else:
            self.register_buffer("projection_matrix", None)

    def apply_feature_transform(self, raw_features: Tensor) -> Tensor:
        """Apply scale homothety and optional causal projection to raw 512-dim features."""
        transformed = raw_features
        if self.feature_scale != 1.0:
            transformed = transformed * self.feature_scale
        if self.projection_matrix is not None:
            transformed = transformed @ self.projection_matrix.to(
                device=transformed.device, dtype=transformed.dtype
            ).T
        if self.post_projection_scale != 1.0:
            transformed = transformed * self.post_projection_scale
        return transformed

    def _run_backbone_fp32(self, tensor: Tensor) -> Tensor:
        """Forward normalized RGB through the frozen ResNet-18 with optional IEEE FP32 guard."""
        if self.strict_fp32 and tensor.is_cuda:
            with torch.backends.cudnn.flags(
                enabled=torch.backends.cudnn.enabled,
                benchmark=torch.backends.cudnn.benchmark,
                deterministic=torch.backends.cudnn.deterministic,
                allow_tf32=False,
            ):
                return cast(Tensor, self.backbone(tensor))
        return cast(Tensor, self.backbone(tensor))

    def extract_features(self, inputs: Tensor) -> Tensor:
        """Return transformed frozen features for RGB images, or pass through cached 2D features."""
        if inputs.ndim == 2 and inputs.shape[1] == self.feature_dim:
            return inputs
        if self.stem == "imagenet":
            raw_features = super().extract_features(inputs)
            return self.apply_feature_transform(raw_features)

        if inputs.ndim != 4 or inputs.shape[1] != 3 or inputs.shape[-2] != inputs.shape[-1]:
            raise ValueError("Expected normalized RGB (N,3,H,W) or features (N,512).")
        self.backbone.eval()
        rgb = inputs * self.input_std + self.input_mean
        normed = (rgb - self.backbone_mean) / self.backbone_std
        raw_features = self._run_backbone_fp32(normed)
        return self.apply_feature_transform(raw_features)

    def feature_signature(self) -> str:
        """Hash exact backbone weights/buffers, stem, stats, scales, and projection matrix."""
        digest = hashlib.sha256(super().feature_signature().encode("utf-8"))
        digest.update(b"checkpoint_frozen_resnet18_v2")
        digest.update(f"{self.stem}|{self.input_dataset}|{self.backbone_dataset}".encode())
        digest.update(struct.pack("<dd", self.feature_scale, self.post_projection_scale))
        if self.projection_matrix is not None:
            digest.update(b"projection_matrix_fp32")
            digest.update(self.projection_matrix.detach().cpu().contiguous().numpy().tobytes())
        else:
            digest.update(b"no_projection_matrix")
        return digest.hexdigest()
