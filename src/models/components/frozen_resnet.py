"""Frozen ImageNet ResNet-18 features with a trainable CIFAR classifier head."""

import hashlib
from typing import Self, cast

import torch
from torch import Tensor, nn
from torchvision.models import ResNet18_Weights, resnet18


class FrozenResNet18Classifier(nn.Module):
    """Accept CIFAR-normalized RGB or cached 512-dimensional frozen features.

    The encoder stays in evaluation mode, including BatchNorm buffers. Its
    forward intentionally permits activation gradients when inputs require them;
    this supports attribution without making any backbone parameter trainable.
    """

    feature_dim = 512
    cam_target_layer = "backbone.layer4.1"
    input_mean: Tensor
    input_std: Tensor

    def __init__(
        self,
        num_classes: int = 10,
        weights: str | None = "IMAGENET1K_V1",
        strict_fp32: bool = True,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least two.")
        selected = None if weights is None else ResNet18_Weights[weights]
        self.backbone = resnet18(weights=selected)
        self.backbone.fc = nn.Identity()
        self.backbone.requires_grad_(False).eval()
        self.classifier = nn.Linear(self.feature_dim, num_classes)
        # Undo CIFAR normalization, resize the full square image to 224 and
        # normalize with ImageNet statistics. No border cropping: resized CAMs
        # then align with every pixel of the original CIFAR image.
        self.preprocess = ResNet18_Weights.IMAGENET1K_V1.transforms(
            resize_size=224, crop_size=224, antialias=True
        )
        self.weights_name = weights
        self.strict_fp32 = strict_fp32
        self.register_buffer(
            "input_mean", torch.tensor([0.4914, 0.4822, 0.4465])[None, :, None, None]
        )
        self.register_buffer(
            "input_std", torch.tensor([0.2470, 0.2435, 0.2616])[None, :, None, None]
        )

    def train(self, mode: bool = True) -> Self:
        """Train only the head; leave all backbone BatchNorm statistics fixed."""
        super().train(mode)
        self.backbone.eval()
        return self

    def extract_features(self, inputs: Tensor) -> Tensor:
        """Return frozen features while retaining a requested activation graph."""
        if inputs.ndim == 2 and inputs.shape[1] == self.feature_dim:
            return inputs
        if inputs.ndim != 4 or inputs.shape[1] != 3 or inputs.shape[-2] != inputs.shape[-1]:
            raise ValueError("Expected CIFAR-normalized RGB (N,3,H,W) or features (N,512).")
        self.backbone.eval()
        rgb = inputs * self.input_std + self.input_mean
        if self.strict_fp32 and inputs.is_cuda:
            # Batch-64 caching and single-image CAMs may otherwise select
            # different TF32 convolution kernels and flip near-tied decisions.
            with torch.backends.cudnn.flags(
                enabled=torch.backends.cudnn.enabled,
                benchmark=torch.backends.cudnn.benchmark,
                deterministic=torch.backends.cudnn.deterministic,
                allow_tf32=False,
            ):
                return cast(Tensor, self.backbone(self.preprocess(rgb)))
        return cast(Tensor, self.backbone(self.preprocess(rgb)))

    def forward(self, inputs: Tensor) -> Tensor:
        """Classify raw normalized images or precomputed frozen features."""
        return cast(Tensor, self.classifier(self.extract_features(inputs)))

    def feature_signature(self) -> str:
        """Identify exact frozen weights, buffers and preprocessing for cache reuse."""
        digest = hashlib.sha256(repr(self.preprocess).encode())
        if self.strict_fp32:
            digest.update(b"cudnn_convolution_ieee_fp32_v1")
        for name, value in self.state_dict().items():
            if not name.startswith("classifier."):
                digest.update(name.encode())
                digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()
