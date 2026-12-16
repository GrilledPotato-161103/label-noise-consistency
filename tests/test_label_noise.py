"""Tests for fixed dataset corruption and classification random flips."""

import pickle
import random
from collections import Counter
from typing import Generic, TypeVar
from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from src.data.components.label_noise import LabelNoisedDataset
from src.data.components.label_noise.classification import RandomFlipNoise

Label = TypeVar("Label")


class ToyDataset(Dataset[tuple[torch.Tensor, Label]], Generic[Label]):
    """Keep sample inputs and labels available for mutation checks."""

    def __init__(self, labels: list[Label]) -> None:
        """Initialize a small in-memory dataset."""
        self.labels = labels
        self.inputs = [torch.tensor([float(index)]) for index in range(len(labels))]

    def __len__(self) -> int:
        """Return the number of stored labels."""
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, Label]:
        """Return stored samples without copying them."""
        return self.inputs[index], self.labels[index]


def test_fixed_noise_and_input_preservation() -> None:
    """Labels are corrupted once while base samples and subsequent inputs survive."""
    base = ToyDataset([0, 1, 2])
    scheme = Mock(side_effect=lambda label: (label + 1) % 3)
    dataset = LabelNoisedDataset(base, scheme)
    assert len(dataset) == len(base)
    assert dataset.noisy_labels == (1, 2, 0)
    assert scheme.call_count == len(base)
    for _ in range(2):
        for index in range(len(dataset)):
            inputs, label = dataset[index]
            assert inputs is base.inputs[index]
            assert label == (index + 1) % 3
    assert scheme.call_count == len(base)
    assert base.labels == [0, 1, 2]
    base.inputs[0] = torch.tensor([99.0])
    assert dataset[0][0] is base.inputs[0]
    assert dataset[-1][1] == dataset[2][1]
    with pytest.raises(IndexError):
        dataset[3]


def test_mutating_scheme_preserves_clean_labels() -> None:
    """A callable changing a mutable label cannot change the base dataset."""
    base = ToyDataset([torch.tensor(0), torch.tensor(1)])
    dataset = LabelNoisedDataset(base, lambda label: label.add_(1))
    assert [label.item() for label in base.labels] == [0, 1]
    assert [label.item() for label in dataset.noisy_labels] == [1, 2]


def test_empty_dataset() -> None:
    """Empty datasets require no calls to the noise scheme."""
    base: ToyDataset[int] = ToyDataset([])
    scheme = Mock()
    dataset = LabelNoisedDataset(base, scheme)
    assert len(dataset) == 0
    assert dataset.noisy_labels == ()
    scheme.assert_not_called()


def test_subset_and_dataloader() -> None:
    """Only wrapped split labels change, and batches contain integer targets."""
    base = ToyDataset([0, 1, 2, 0, 1, 2])
    train = Subset(base, [4, 0, 2])
    dataset = LabelNoisedDataset(train, RandomFlipNoise(num_classes=3, noise_rate=1.0))
    inputs, labels = next(iter(DataLoader(dataset, batch_size=3)))
    torch.testing.assert_close(inputs[:, 0], torch.tensor([4.0, 0.0, 2.0]))
    assert labels.dtype == torch.int64
    assert all(label != clean for label, clean in zip(labels.tolist(), [1, 0, 2]))
    assert base.labels == [0, 1, 2, 0, 1, 2]
    restored = pickle.loads(pickle.dumps(dataset))
    assert restored.noisy_labels == dataset.noisy_labels
    assert [restored[index][1] for index in range(len(restored))] == labels.tolist()


@pytest.mark.parametrize("num_classes", [2, 3, 10])
@pytest.mark.parametrize("noise_rate", [0.0, 1.0])
def test_random_flip_endpoints(num_classes: int, noise_rate: float) -> None:
    """Zero noise is the identity; full noise always changes to a valid class."""
    scheme = RandomFlipNoise(num_classes, noise_rate)
    for label in range(num_classes):
        for _ in range(20):
            noised = scheme(label)
            assert isinstance(noised, int)
            assert 0 <= noised < num_classes
            assert (noised != label) == bool(noise_rate)


def test_seed_reproducibility_and_global_rng_isolation() -> None:
    """A seed reproduces corruption independently of unrelated random draws."""
    labels = list(range(10)) * 100
    python_state = random.getstate()
    torch_state = torch.random.get_rng_state().clone()
    first = RandomFlipNoise(10, 0.4, seed=123)
    expected = [first(label) for label in labels]
    assert random.getstate() == python_state
    assert torch.equal(torch.random.get_rng_state(), torch_state)
    random.Random(999).random()
    second = RandomFlipNoise(10, 0.4, seed=123)
    assert [second(label) for label in labels] == expected
    other = RandomFlipNoise(10, 0.4, seed=124)
    assert [other(label) for label in labels] != expected


def test_random_flip_distribution() -> None:
    """The configured flip probability and uniform alternative classes are respected."""
    scheme = RandomFlipNoise(5, 0.4, seed=42)
    counts = Counter(scheme(2) for _ in range(20_000))
    assert abs(counts[2] / 20_000 - 0.6) < 0.02
    for label in (0, 1, 3, 4):
        assert abs(counts[label] / 20_000 - 0.1) < 0.02


@pytest.mark.parametrize("num_classes", [-1, 0, 1])
def test_invalid_class_count(num_classes: int) -> None:
    """At least two classes are required to select a different label."""
    with pytest.raises(ValueError, match="num_classes"):
        RandomFlipNoise(num_classes, 0.5)


@pytest.mark.parametrize("noise_rate", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_noise_rate(noise_rate: float) -> None:
    """Probabilities must be finite and within the closed unit interval."""
    with pytest.raises(ValueError, match="noise_rate"):
        RandomFlipNoise(10, noise_rate)


@pytest.mark.parametrize("label", [-1, 10])
def test_invalid_label_range(label: int) -> None:
    """Invalid labels fail even when the configured noise rate is zero."""
    with pytest.raises(ValueError, match="label"):
        RandomFlipNoise(10, 0.0)(label)


def test_non_integer_labels_and_classes() -> None:
    """Fractional labels and class counts cannot be silently truncated."""
    with pytest.raises(TypeError):
        RandomFlipNoise(3.5, 0.5)
    with pytest.raises(TypeError):
        RandomFlipNoise(10, 0.5)(1.5)
