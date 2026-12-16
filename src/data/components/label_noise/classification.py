"""Callable noise schemes for integer classification labels."""

import csv
import json
import operator
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import accumulate
from math import ceil, fsum, isclose, isfinite, ulp
from pathlib import Path
from typing import Literal

TransitionMatrix = tuple[tuple[float, ...], ...]


@dataclass
class RandomFlipNoise:
    """Flip a label uniformly to a different class with probability ``noise_rate``.

    Labels must be integer class indices in ``[0, num_classes)``. Each call samples
    independently, so the observed fraction of changed labels can differ from
    ``noise_rate``. Use LabelNoisedDataset to sample once per dataset entry.

    A private random generator makes seeded calls reproducible without changing
    Python's or PyTorch's global random state. Construct a new scheme with the same
    seed to reproduce the same sequence of corrupted labels.

    Args:
        num_classes: Number of classes, at least two.
        noise_rate: Probability of changing each label, between zero and one.
        seed: Random seed; None selects a seed from system entropy.
    """

    num_classes: int
    noise_rate: float
    seed: int | None = 42
    _rng: random.Random = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate the configuration and initialize an independent generator."""
        self.num_classes = operator.index(self.num_classes)
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least 2.")
        if not 0.0 <= self.noise_rate <= 1.0:
            raise ValueError("noise_rate must be between 0 and 1.")
        self._rng = random.Random(self.seed)

    def __call__(self, label: int) -> int:
        """Return a clean or randomly flipped label.

        Args:
            label: Integer class index in the configured class range.

        Returns:
            The input label or a uniformly chosen different class index.

        Raises:
            TypeError: If the label is not an integer class index.
            ValueError: If the label is outside the configured class range.
        """
        label = operator.index(label)
        if not 0 <= label < self.num_classes:
            raise ValueError(f"label must be between 0 and {self.num_classes - 1}.")
        if self._rng.random() >= self.noise_rate:
            return label

        replacement = self._rng.randrange(self.num_classes - 1)
        return replacement + int(replacement >= label)


def _probability_row(values: Sequence[float], size: int, name: str) -> tuple[float, ...]:
    """Validate a distribution and normalize only floating-point roundoff."""
    row = tuple(float(value) for value in values)
    if len(row) != size:
        raise ValueError(f"{name} must have length {size}.")
    if any(not isfinite(value) or not 0.0 <= value <= 1.0 for value in row):
        raise ValueError(f"{name} must contain finite probabilities between 0 and 1.")
    total = fsum(row)
    if not isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"{name} probabilities must sum to 1; got {total}.")
    return tuple(value / total for value in row)


def _matrix_product(left: TransitionMatrix, right: TransitionMatrix) -> TransitionMatrix:
    """Multiply square matrices without adding a graph or array dependency."""
    columns = tuple(zip(*right))
    return tuple(
        tuple(fsum(a * b for a, b in zip(row, column)) for column in columns) for row in left
    )


def _load_transition_matrix(path: Path) -> TransitionMatrix:
    """Read a numeric matrix from JSON, headerless CSV, or a non-pickled NPY file."""
    suffix = path.suffix.lower()
    values: object
    if suffix == ".json":
        with path.open(encoding="utf-8-sig") as stream:
            values = json.load(stream)
    elif suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            values = list(csv.reader(stream))
    elif suffix == ".npy":
        import numpy as np

        with path.open("rb") as stream:
            array = np.load(stream, allow_pickle=False)
            if not isinstance(array, np.ndarray) or array.ndim != 2:
                raise ValueError(f"{path} must contain a two-dimensional NumPy array.")
            values = array.tolist()
    else:
        raise ValueError("transition_matrix_path must have a .json, .csv, or .npy extension.")
    if not isinstance(values, list) or any(not isinstance(row, list) for row in values):
        raise ValueError(f"Transition matrix in {path} must be a two-dimensional array.")
    try:
        return tuple(tuple(float(value) for value in row) for row in values)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Transition matrix in {path} must contain numeric entries.") from error


@dataclass(frozen=True)
class GraphStructuredNoise:
    """Propagate integer labels through a weighted directed graph.

    ``transition_matrix[i][j]`` is the probability of taking edge ``i -> j``
    during ONE propagation step. Every row sums to one. With probability
    ``noise_rate``, a label walks ``num_propagations`` steps; otherwise it stays
    clean. Cycles and self-loops can return a selected label to its original
    class, so selection rate and final changed-label rate are different.
    ``effective_transition_matrix`` and ``expected_noise_rate`` expose the latter.

    Supply an explicit row-stochastic matrix through ``graph`` or load one from
    ``transition_matrix_path`` to specify exact edge probabilities. Otherwise,
    graph-generation options create a graph with at least one outgoing
    off-diagonal edge per class. Generated random graphs
    optionally include a spanning directed cycle to guarantee strong connectivity.
    Density counts off-diagonal edges only. Graphs and their configuration are
    immutable after construction; private sampling state advances on each call.

    Args:
        num_classes: Number of integer classes, at least two.
        noise_rate: Probability of selecting each sample for a walk, in [0, 1].
            This is a Bernoulli probability, not an exact dataset quota.
        num_propagations: Number of graph edges traversed, at least zero. Zero
            gives identity noise. Multiple steps may revisit any class.
        density: Target fraction of possible directed off-diagonal edges. None
            selects the minimum, 1 / (num_classes - 1). Otherwise require this
            minimum <= density <= 1. The edge count is rounded up.
        uniformity: Blend of equal and random outgoing weights, in [0, 1]. One
            gives equal weights; zero gives Dirichlet(1) weights. Intermediate
            values blend these distributions on each row's off-diagonal edges.
        topology: "random" for random edges or "ring" for 0 -> 1 -> ... -> 0.
            A ring requires minimum density (or None).
        ensure_connected: Include a random spanning cycle in generated random
            graphs. If False, only nonempty outgoing rows are guaranteed.
        self_loop_probability: Diagonal probability in generated graphs, in
            [0, 1). The remaining probability is allocated to outgoing edges.
        graph: Optional num_classes-by-num_classes transition matrix. Entries
            must be finite, nonnegative, and each row must sum to one. Supports
            arbitrary cycles, disconnected components and absorbing classes.
            Copied on construction; generation options do not modify it.
        graph_seed: Seed for graph generation, independent of sampling.
        seed: Seed for selection and graph walks. None uses system entropy.
        transition_matrix_path: Optional path to a JSON array of rows, headerless
            CSV, or numeric NumPy .npy file. Relative paths resolve against the
            current working directory. Mutually exclusive with graph. Loaded
            once and validated just like graph; generation settings do not
            modify the loaded matrix. Preserve the class order, seed, noise_rate,
            num_propagations and input sample order to replay the same labels.
    """

    num_classes: int
    noise_rate: float
    num_propagations: int = 1
    density: float | None = None
    uniformity: float = 1.0
    topology: Literal["random", "ring"] = "random"
    ensure_connected: bool = True
    self_loop_probability: float = 0.0
    graph: Sequence[Sequence[float]] | None = field(default=None, repr=False, compare=False)
    graph_seed: int | None = 42
    seed: int | None = 42
    transition_matrix_path: str | Path | None = field(default=None, kw_only=True, compare=False)
    _transition_matrix: TransitionMatrix = field(init=False, repr=False)
    _cumulative_weights: TransitionMatrix = field(init=False, repr=False, compare=False)
    _rng: random.Random = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate configuration, freeze the graph, and prepare private sampling."""
        num_classes = operator.index(self.num_classes)
        num_propagations = operator.index(self.num_propagations)
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")
        if num_propagations < 0:
            raise ValueError("num_propagations must be at least 0.")
        object.__setattr__(self, "num_classes", num_classes)
        object.__setattr__(self, "num_propagations", num_propagations)
        for name in ("noise_rate", "uniformity"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1.")
        if not 0.0 <= self.self_loop_probability < 1.0:
            raise ValueError("self_loop_probability must be between 0 (inclusive) and 1.")
        if self.topology not in ("random", "ring"):
            raise ValueError("topology must be 'random' or 'ring'.")
        if self.density is not None and not 0.0 <= self.density <= 1.0:
            raise ValueError("density must be between 0 and 1.")

        graph = self.graph
        if self.transition_matrix_path is not None:
            if graph is not None:
                raise ValueError("graph and transition_matrix_path are mutually exclusive.")
            graph = _load_transition_matrix(Path(self.transition_matrix_path))
        if graph is None:
            matrix = self._generate_graph()
        else:
            if len(graph) != num_classes:
                raise ValueError(f"graph must have {num_classes} rows.")
            matrix = tuple(
                _probability_row(row, num_classes, f"graph row {index}")
                for index, row in enumerate(graph)
            )
            if self.graph is not None:
                object.__setattr__(self, "graph", matrix)
        object.__setattr__(self, "_transition_matrix", matrix)
        object.__setattr__(
            self, "_cumulative_weights", tuple(tuple(accumulate(row)) for row in matrix)
        )
        object.__setattr__(self, "_rng", random.Random(self.seed))

    def _generate_graph(self) -> TransitionMatrix:
        """Generate an exact rounded edge count before sampling row weights."""
        size = self.num_classes
        possible_edges = size * (size - 1)
        minimum_density = 1.0 / (size - 1)
        density = minimum_density if self.density is None else self.density
        if density < minimum_density:
            raise ValueError(
                f"density must be at least {minimum_density} for {size} nonempty rows."
            )
        edge_count = max(size, ceil(density * possible_edges))
        if self.topology == "ring" and edge_count != size:
            raise ValueError("topology='ring' requires minimum density or density=None.")

        rng = random.Random(self.graph_seed)
        neighbors: list[set[int]] = [set() for _ in range(size)]
        if self.topology == "ring" or self.ensure_connected:
            order = list(range(size))
            if self.topology == "random":
                rng.shuffle(order)
            for index, source in enumerate(order):
                neighbors[source].add(order[(index + 1) % size])
        else:
            for source in range(size):
                target = rng.randrange(size - 1)
                neighbors[source].add(target + int(target >= source))

        candidates = [
            (source, target)
            for source in range(size)
            for target in range(size)
            if source != target and target not in neighbors[source]
        ]
        for source, target in rng.sample(candidates, edge_count - size):
            neighbors[source].add(target)

        rows = []
        for source, targets in enumerate(neighbors):
            # Normalized independent exponentials give Dirichlet(1) weights.
            # The floor keeps selected edges positive even for an exact zero draw.
            random_weights = [max(rng.expovariate(1.0), ulp(1.0)) for _ in targets]
            total = fsum(random_weights)
            row = [0.0] * size
            row[source] = self.self_loop_probability
            for target, weight in zip(sorted(targets), random_weights):
                probability = self.uniformity / len(targets) + (1.0 - self.uniformity) * (
                    weight / total
                )
                row[target] = (1.0 - self.self_loop_probability) * probability
            rows.append(_probability_row(row, size, f"generated graph row {source}"))
        return tuple(rows)

    @property
    def transition_matrix(self) -> TransitionMatrix:
        """Return immutable one-step probabilities, with source classes on rows."""
        return self._transition_matrix

    @property
    def realized_density(self) -> float:
        """Return the fraction of possible off-diagonal edges actually present."""
        edges = sum(
            value > 0.0
            for source, row in enumerate(self.transition_matrix)
            for target, value in enumerate(row)
            if source != target
        )
        return edges / (self.num_classes * (self.num_classes - 1))

    @property
    def effective_transition_matrix(self) -> TransitionMatrix:
        """Return final probabilities (1 - noise_rate) I + noise_rate P**steps.

        Computed on demand with exponentiation by squaring; does not consume any
        random state. Includes both selection and possible returns through cycles.
        """
        size = self.num_classes
        result = tuple(tuple(float(i == j) for j in range(size)) for i in range(size))
        factor = self.transition_matrix
        exponent = self.num_propagations
        while exponent:
            if exponent % 2:
                result = _matrix_product(result, factor)
            exponent //= 2
            if exponent:
                factor = _matrix_product(factor, factor)
        return tuple(
            tuple(
                (1.0 - self.noise_rate) * float(source == target) + self.noise_rate * value
                for target, value in enumerate(row)
            )
            for source, row in enumerate(result)
        )

    def expected_noise_rate(self, class_probabilities: Sequence[float] | None = None) -> float:
        """Return the expected fraction of final labels different from their source.

        Args:
            class_probabilities: Clean-label class proportions, summing to one.
                Defaults to balanced classes. This is an expectation, not a quota.
        """
        probabilities = (
            (1.0 / self.num_classes,) * self.num_classes
            if class_probabilities is None
            else _probability_row(class_probabilities, self.num_classes, "class_probabilities")
        )
        matrix = self.effective_transition_matrix
        return fsum(
            probability * (1.0 - matrix[index][index])
            for index, probability in enumerate(probabilities)
        )

    def __call__(self, label: int) -> int:
        """Select a label for propagation and sample one outgoing edge at each step.

        Args:
            label: Integer class index in [0, num_classes).

        Returns:
            Final class, which may equal the source even after propagation.

        Raises:
            TypeError: If the label is not an integer class index.
            ValueError: If the label is outside the configured class range.
        """
        label = operator.index(label)
        if not 0 <= label < self.num_classes:
            raise ValueError(f"label must be between 0 and {self.num_classes - 1}.")
        if self.num_propagations == 0 or self._rng.random() >= self.noise_rate:
            return label
        for _ in range(self.num_propagations):
            label = self._rng.choices(
                range(self.num_classes), cum_weights=self._cumulative_weights[label], k=1
            )[0]
        return label
