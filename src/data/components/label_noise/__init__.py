"""Dataset wrappers for reproducible label-noise experiments."""

from collections.abc import Callable, Sized
from copy import deepcopy
from typing import TypeVar, cast

from torch.utils.data import Dataset

Input = TypeVar("Input")
Label = TypeVar("Label")


class LabelNoisedDataset(Dataset[tuple[Input, Label]]):
    """Wrap a map-style dataset with fixed, independently corrupted labels.

    The noise scheme receives one clean label and returns its corrupted label.
    Labels are generated once during initialization and reused across epochs and
    data loader workers. Inputs and their transforms are retrieved from the base
    dataset on each access. The base dataset's labels are never overwritten.

    Initialization reads every sample once, including any dataset transforms,
    and caches clean and noisy labels for correction diagnostics. Wrap the
    training split to leave validation and test labels clean.
    """

    def __init__(
        self,
        dataset: Dataset[tuple[Input, Label]],
        noise_scheme: Callable[[Label], Label],
    ) -> None:
        """Generate and cache a corrupted label for each sample.

        Args:
            dataset: Sized dataset returning an input and a label per sample.
            noise_scheme: Callable applied once to an independent copy of each label.
        """
        self.dataset = dataset
        self.noise_scheme = noise_scheme
        self.clean_labels: tuple[Label, ...] = tuple(
            deepcopy(dataset[index][1]) for index in range(len(cast(Sized, dataset)))
        )
        self.noisy_labels: tuple[Label, ...] = tuple(
            noise_scheme(deepcopy(label)) for label in self.clean_labels
        )

    def __len__(self) -> int:
        """Return the number of samples with cached noisy labels."""
        return len(self.noisy_labels)

    def __getitem__(self, index: int) -> tuple[Input, Label]:
        """Return the current input and the sample's fixed corrupted label."""
        label = self.noisy_labels[index]
        inputs, _ = self.dataset[index]
        return inputs, label
