"""Display Grad-CAM attribution and derive explicitly heuristic decision ROIs."""

import torch
from torch import Tensor


def _validate_heatmaps(heatmaps: Tensor) -> None:
    if (
        heatmaps.ndim != 4
        or heatmaps.shape[1] != 1
        or min(heatmaps.shape) < 1
        or not heatmaps.is_floating_point()
        or not torch.isfinite(heatmaps).all()
        or bool(((heatmaps < 0) | (heatmaps > 1)).any())
    ):
        raise ValueError("heatmaps must be finite normalized floating-point tensors (N,1,H,W).")


def cam_bounding_boxes(
    heatmaps: Tensor, threshold: float = 0.6
) -> list[tuple[int, int, int, int] | None]:
    """Enclose all pixels at/above a relative CAM threshold; x1/y1 are exclusive.

    Zero maps yield None. These regions describe attribution and are not object
    masks, calibrated confidence regions, or validated segmentation/localization.
    """
    _validate_heatmaps(heatmaps)
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0,1].")
    boxes: list[tuple[int, int, int, int] | None] = []
    for heatmap in heatmaps.detach():
        positions = torch.nonzero(heatmap[0] >= threshold)
        if not len(positions):
            boxes.append(None)
        else:
            minimum, maximum = positions.amin(0), positions.amax(0) + 1
            boxes.append((int(minimum[1]), int(minimum[0]), int(maximum[1]), int(maximum[0])))
    return boxes


def overlay_heatmaps(
    images: Tensor, heatmaps: Tensor, alpha: float = 0.5, colormap: str = "turbo"
) -> Tensor:
    """Blend normalized CAM strength over raw RGB images in [0,1]. Zero maps preserve RGB."""
    import matplotlib

    _validate_heatmaps(heatmaps)
    if (
        images.ndim != 4
        or images.shape[1] != 3
        or images.shape[0] != len(heatmaps)
        or images.shape[-2:] != heatmaps.shape[-2:]
        or not images.is_floating_point()
        or not torch.isfinite(images).all()
        or bool(((images < 0) | (images > 1)).any())
    ):
        raise ValueError("images must be finite RGB (N,3,H,W) tensors in [0,1] matching heatmaps.")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0,1].")
    colors = matplotlib.colormaps[colormap](heatmaps.detach().cpu().float().numpy()[:, 0])[
        ..., :3
    ].copy()
    rgb = torch.from_numpy(colors).permute(0, 3, 1, 2).to(device=images.device, dtype=images.dtype)
    strength = alpha * heatmaps.detach().to(device=images.device, dtype=images.dtype)
    return ((1 - strength) * images.detach() + strength * rgb).clamp(0, 1)
