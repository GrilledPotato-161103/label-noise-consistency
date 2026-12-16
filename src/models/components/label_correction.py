"""Core classifier and label-correction network components for EBOMLC.

Contains:
- ``LabelCorrectionNetwork``: maps `(features, observed_label)` to a categorical
  distribution over corrected classes. Features are detached by default during
  training so meta-gradients never perturb the feature representation; attribution
  code may pass ``detach_features=False`` explicitly to compute Grad-CAM maps.
- ``TinyImageClassifier``: compact two-convolution CNN used for fast CPU/smoke runs.
"""

from typing import cast

import torch
from torch import Tensor, nn


class LabelCorrectionNetwork(nn.Module):
    """Predict corrected class probabilities from detached features and observed labels.

    Architecture:
        ``concat(features, Embedding(observed_label)) -> Linear -> Tanh -> Dropout
        -> Linear -> Tanh -> Linear -> Softmax``
    """

    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.3,
    ) -> None:
        """Build the observed-label embedding and three-layer tanh correction MLP.

        Args:
            feature_dim: Dimensionality of input representation (e.g., 512 for ResNet-18
                or 3072 for flattened 32x32x3 CIFAR-10 pixels).
            num_classes: Number of classification classes.
            embedding_dim: Size of the learned observed-label embedding vector.
            hidden_dim: Width of the two hidden MLP layers.
            dropout: Dropout probability applied after the first hidden layer.
        """
        super().__init__()
        if min(feature_dim, embedding_dim, hidden_dim) < 1 or num_classes < 2:
            raise ValueError("Network dimensions must be positive and num_classes at least two.")
        self.embedding = nn.Embedding(num_classes, embedding_dim)
        self.net = nn.Sequential(
            nn.Linear(feature_dim + embedding_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_classes),
        )

    def logits(self, features: Tensor, labels: Tensor, *, detach_features: bool = True) -> Tensor:
        """Compute unnormalized class logits for `(features, observed_labels)`.

        Args:
            features: Feature tensor of shape `(batch, feature_dim)`.
            labels: Observed integer class indices of shape `(batch,)`.
            detach_features: Keep True during training; set False only for spatial
                or feature attribution (e.g., Grad-CAM through a frozen backbone).
        """
        values = features.detach() if detach_features else features
        return cast(Tensor, self.net(torch.cat((values, self.embedding(labels)), dim=-1)))

    def forward(self, features: Tensor, labels: Tensor) -> Tensor:
        """Return categorical label-correction probabilities `(batch, num_classes)`."""
        return self.logits(features, labels).softmax(dim=-1)


class TinyImageClassifier(nn.Module):
    """Compact two-conv image classifier for fast local and smoke experiments."""

    def __init__(self, num_classes: int = 10, channels: int = 3, width: int = 16) -> None:
        """Build two 3x3 convolutions, global average pooling, and a linear head."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, width, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(width, 2 * width, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(2 * width, num_classes),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        """Return unnormalized class logits of shape `(batch, num_classes)`."""
        return cast(Tensor, self.net(inputs))
