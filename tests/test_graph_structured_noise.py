"""Behavioral and probabilistic checks for graph-structured classification noise."""

import csv
import json
import pickle
import random
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from math import ceil
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data.components.label_noise import LabelNoisedDataset
from src.data.components.label_noise.classification import GraphStructuredNoise


@pytest.mark.parametrize("steps", [0, 1, 2, 3, 4, 17])
def test_ring_propagates_and_can_return_to_source(steps: int) -> None:
    """A deterministic ring traverses exactly the requested number of edges."""
    scheme = GraphStructuredNoise(3, 1.0, num_propagations=steps, topology="ring")
    for label in range(3):
        assert scheme(label) == (label + steps) % 3
    assert scheme.realized_density == 0.5
    assert scheme.expected_noise_rate() == float(steps % 3 != 0)


@pytest.mark.parametrize("num_classes", [2, 3, 10])
def test_zero_selection_rate_preserves_labels(num_classes: int) -> None:
    """The gate leaves every label clean even with a dense nontrivial graph."""
    scheme = GraphStructuredNoise(num_classes, 0.0, density=1.0)
    assert [scheme(label) for label in range(num_classes)] == list(range(num_classes))
    np.testing.assert_allclose(scheme.effective_transition_matrix, np.eye(num_classes))
    assert scheme.expected_noise_rate() == 0.0


@pytest.mark.parametrize("ensure_connected", [False, True])
@pytest.mark.parametrize("density", [None, 0.2, 0.333, 1.0])
@pytest.mark.parametrize("uniformity", [0.0, 0.4, 1.0])
def test_generated_graph_invariants(
    ensure_connected: bool, density: float | None, uniformity: float
) -> None:
    """Every row is stochastic and has an outgoing edge at the promised density."""
    scheme = GraphStructuredNoise(
        10,
        1.0,
        density=density,
        uniformity=uniformity,
        ensure_connected=ensure_connected,
        self_loop_probability=0.2,
    )
    matrix = np.asarray(scheme.transition_matrix)
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(matrix.diagonal(), 0.2)
    assert np.isfinite(matrix).all()
    assert (matrix >= 0.0).all()
    np.fill_diagonal(matrix, 0.0)
    assert (matrix > 0.0).any(axis=1).all()
    edge_count = 10 if density is None else max(10, ceil(density * 90))
    assert np.count_nonzero(matrix) == edge_count
    assert scheme.realized_density == edge_count / 90
    if ensure_connected:
        reachability = np.eye(10) + matrix
        assert (np.linalg.matrix_power(reachability, 9) > 0.0).all()
    if uniformity == 1.0:
        for row in matrix:
            outgoing = row[row > 0.0]
            np.testing.assert_allclose(outgoing, np.full(len(outgoing), 0.8 / len(outgoing)))


def test_uniformity_blends_weights_without_changing_topology() -> None:
    """Uniformity changes weights on a fixed seeded edge set."""
    random_weights = np.asarray(
        GraphStructuredNoise(8, 1.0, density=0.6, uniformity=0.0).transition_matrix
    )
    equal_weights = np.asarray(
        GraphStructuredNoise(8, 1.0, density=0.6, uniformity=1.0).transition_matrix
    )
    blended = np.asarray(
        GraphStructuredNoise(8, 1.0, density=0.6, uniformity=0.3).transition_matrix
    )
    assert np.array_equal(random_weights > 0.0, equal_weights > 0.0)
    assert not np.allclose(random_weights, equal_weights)
    np.testing.assert_allclose(blended, 0.3 * equal_weights + 0.7 * random_weights)


def test_explicit_edge_probability_and_selection_gate() -> None:
    """An edge of 0.3 is sampled 30% of selected one-step walks from its source."""
    graph = [[0.0, 0.3, 0.7], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    selected = GraphStructuredNoise(3, 1.0, graph=graph, seed=7)
    gated = GraphStructuredNoise(3, 0.4, graph=graph, seed=7)
    selected_counts = Counter(selected(0) for _ in range(30_000))
    gated_counts = Counter(gated(0) for _ in range(30_000))
    assert selected_counts[0] == 0
    assert selected_counts[1] / 30_000 == pytest.approx(0.3, abs=0.01)
    assert selected_counts[2] / 30_000 == pytest.approx(0.7, abs=0.01)
    for label, probability in enumerate((0.6, 0.12, 0.28)):
        assert gated_counts[label] / 30_000 == pytest.approx(probability, abs=0.01)


@pytest.mark.parametrize("steps", [0, 1, 2, 3, 8, 19])
def test_multistep_probabilities_match_matrix_power(steps: int) -> None:
    """Effective probabilities include the gate, cycles, and self-transitions."""
    graph = [[0.2, 0.3, 0.5], [0.0, 0.4, 0.6], [0.8, 0.2, 0.0]]
    scheme = GraphStructuredNoise(3, 0.6, num_propagations=steps, graph=graph)
    expected = 0.4 * np.eye(3) + 0.6 * np.linalg.matrix_power(np.asarray(graph), steps)
    np.testing.assert_allclose(scheme.effective_transition_matrix, expected, atol=1e-14)
    np.testing.assert_allclose(np.sum(scheme.effective_transition_matrix, axis=1), 1.0)
    counts = Counter(scheme(0) for _ in range(20_000))
    for target in range(3):
        assert counts[target] / 20_000 == pytest.approx(expected[0, target], abs=0.015)


def test_self_loops_absorbing_classes_and_class_proportions() -> None:
    """Expected noise accounts for the clean class distribution and absorbing states."""
    graph = [[1.0, 0.0, 0.0], [0.0, 0.7, 0.3], [0.0, 1.0, 0.0]]
    scheme = GraphStructuredNoise(3, 0.5, graph=graph)
    assert all(scheme(0) == 0 for _ in range(100))
    assert scheme.expected_noise_rate() == pytest.approx(0.5 * (0.0 + 0.3 + 1.0) / 3)
    assert scheme.expected_noise_rate([0.2, 0.3, 0.5]) == pytest.approx(0.295)
    looped_ring = GraphStructuredNoise(3, 1.0, topology="ring", self_loop_probability=0.25)
    counts = Counter(looped_ring(0) for _ in range(20_000))
    assert counts[0] / 20_000 == pytest.approx(0.25, abs=0.015)
    assert counts[2] == 0


def test_seeded_replay_separate_graph_seed_and_global_state() -> None:
    """Graph construction and sampling replay independently without global RNG changes."""
    python_state = random.getstate()
    torch_state = torch.random.get_rng_state().clone()
    numpy_state = np.random.get_state()
    first = GraphStructuredNoise(10, 0.7, 3, density=0.4, uniformity=0.2, seed=10)
    replay = replace(first)
    other_walk = replace(first, seed=11)
    other_graph = replace(first, graph_seed=43)
    assert first.transition_matrix == replay.transition_matrix == other_walk.transition_matrix
    assert first.transition_matrix != other_graph.transition_matrix
    labels = list(range(10)) * 100
    expected = [first(label) for label in labels]
    assert [replay(label) for label in labels] == expected
    assert [other_walk(label) for label in labels] != expected
    assert random.getstate() == python_state
    assert torch.equal(torch.random.get_rng_state(), torch_state)
    after = np.random.get_state()
    assert numpy_state[0] == after[0]
    np.testing.assert_array_equal(numpy_state[1], after[1])
    assert numpy_state[2:] == after[2:]


def test_diagnostics_do_not_advance_sampling_state() -> None:
    """Inspecting the graph does not alter the subsequent noisy dataset."""
    first = GraphStructuredNoise(5, 0.7, 2, density=0.8, uniformity=0.2)
    replay = replace(first)
    first.expected_noise_rate()
    first.expected_noise_rate([0.1, 0.2, 0.1, 0.3, 0.3])
    _ = first.effective_transition_matrix, first.realized_density
    assert [first(i % 5) for i in range(200)] == [replay(i % 5) for i in range(200)]


def test_graph_is_copied_and_configuration_is_frozen() -> None:
    """Mutating input rows cannot change the graph or cached sampling probabilities."""
    graph = [[0.0, 1.0], [1.0, 0.0]]
    scheme = GraphStructuredNoise(2, 1.0, graph=graph)
    graph[0][:] = [1.0, 0.0]
    assert scheme.transition_matrix == ((0.0, 1.0), (1.0, 0.0))
    assert scheme(0) == 1
    with pytest.raises(FrozenInstanceError):
        scheme.noise_rate = 0.0
    restored = pickle.loads(pickle.dumps(scheme))
    assert [restored(i % 2) for i in range(10)] == [scheme(i % 2) for i in range(10)]


def test_dataset_wrapper_caches_graph_walks_and_preserves_clean_data() -> None:
    """The existing wrapper freezes graph noise and remains usable by DataLoader."""
    inputs = torch.arange(12).reshape(6, 2)
    clean = torch.tensor([0, 1, 2, 0, 1, 2])
    scheme = GraphStructuredNoise(3, 1.0, num_propagations=2, topology="ring")
    dataset = LabelNoisedDataset(TensorDataset(inputs, clean), scheme)
    assert dataset.noisy_labels == (2, 0, 1, 2, 0, 1)
    batch_inputs, batch_labels = next(iter(DataLoader(dataset, batch_size=6)))
    torch.testing.assert_close(batch_inputs, inputs)
    assert batch_labels.tolist() == [2, 0, 1, 2, 0, 1]
    assert clean.tolist() == [0, 1, 2, 0, 1, 2]
    restored = pickle.loads(pickle.dumps(dataset))
    assert [restored[i][1] for i in range(len(dataset))] == list(dataset.noisy_labels)


@pytest.mark.parametrize("num_classes", [-1, 0, 1])
def test_invalid_class_counts(num_classes: int) -> None:
    """A classification graph requires at least two classes."""
    with pytest.raises(ValueError, match="num_classes"):
        GraphStructuredNoise(num_classes, 0.5)


@pytest.mark.parametrize("name", ["noise_rate", "uniformity", "density"])
@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_probability_parameters(name: str, value: float) -> None:
    """Probabilities are finite values in the closed unit interval."""
    kwargs = {"noise_rate": 0.5, name: value}
    with pytest.raises(ValueError, match=name):
        GraphStructuredNoise(num_classes=10, **kwargs)


@pytest.mark.parametrize("value", [-0.1, 1.0, float("nan"), float("inf")])
def test_invalid_generated_self_loop_probability(value: float) -> None:
    """Generated off-diagonal edges must keep positive probability."""
    with pytest.raises(ValueError, match="self_loop_probability"):
        GraphStructuredNoise(3, 0.5, self_loop_probability=value)


@pytest.mark.parametrize("value", [0.0, 0.1])
def test_density_cannot_leave_any_row_without_an_outgoing_edge(value: float) -> None:
    """Infeasible low densities fail instead of silently adding extra edges."""
    with pytest.raises(ValueError, match="density"):
        GraphStructuredNoise(3, 0.5, density=value)


def test_invalid_propagation_count() -> None:
    """Negative steps have no forward-walk interpretation."""
    with pytest.raises(ValueError, match="num_propagations"):
        GraphStructuredNoise(3, 0.5, num_propagations=-1)


@pytest.mark.parametrize(("topology", "density"), [("invalid", None), ("ring", 1.0)])
def test_invalid_topology(topology: Literal["random", "ring"], density: float | None) -> None:
    """Only supported topologies and ring-compatible densities are accepted."""
    with pytest.raises(ValueError, match="topology"):
        GraphStructuredNoise(3, 0.5, topology=topology, density=density)


@pytest.mark.parametrize(
    "graph",
    [
        [],
        [[0.0, 1.0]],
        [[0.0, 1.0], [1.0]],
        [[0.0, 1.0], [0.0, 0.0]],
        [[0.0, 1.0], [0.5, 0.7]],
        [[0.0, 1.0], [-0.5, 1.5]],
        [[0.0, 1.0], [float("nan"), 0.0]],
        [[0.0, 1.0], [float("inf"), 0.0]],
    ],
)
def test_invalid_explicit_graph(graph: list[list[float]]) -> None:
    """Bad matrix shapes, sinks, and invalid outgoing probability sums fail."""
    with pytest.raises(ValueError, match="graph"):
        GraphStructuredNoise(2, 0.5, graph=graph)


@pytest.mark.parametrize("probabilities", [[1.0], [0.0, 0.0], [-0.5, 1.5], [0.4, 0.7]])
def test_invalid_clean_class_proportions(probabilities: list[float]) -> None:
    """Dataset-level expected corruption requires a valid class distribution."""
    with pytest.raises(ValueError, match="class_probabilities"):
        GraphStructuredNoise(2, 0.5).expected_noise_rate(probabilities)


@pytest.mark.parametrize("label", [-1, 3])
def test_invalid_labels_are_rejected_before_sampling(label: int) -> None:
    """Labels are checked even with zero selection and zero propagation steps."""
    with pytest.raises(ValueError, match="label"):
        GraphStructuredNoise(3, 0.0, num_propagations=0)(label)


def test_fractional_classes_labels_and_steps_are_not_truncated() -> None:
    """Integer-only arguments follow the existing RandomFlipNoise contract."""
    with pytest.raises(TypeError):
        GraphStructuredNoise(3.5, 0.5)
    with pytest.raises(TypeError):
        GraphStructuredNoise(3, 0.5, num_propagations=1.5)
    with pytest.raises(TypeError):
        GraphStructuredNoise(3, 0.5)(1.5)


def test_explicit_graph_accepts_only_roundoff_normalization() -> None:
    """Tiny input rounding errors are tolerated; general weights are not rescaled."""
    scheme = GraphStructuredNoise(2, 1.0, graph=[[0.3, 0.70000000001], [1.0, 0.0]])
    assert sum(scheme.transition_matrix[0]) == pytest.approx(1.0, abs=1e-15)
    with pytest.raises(ValueError, match="sum to 1"):
        GraphStructuredNoise(2, 1.0, graph=[[0.3, 0.3], [1.0, 0.0]])


@pytest.mark.parametrize("suffix", [".json", ".JSON", ".csv", ".npy"])
def test_saved_matrix_replays_seeded_labels(tmp_path: Path, suffix: str) -> None:
    """Persisting a generated matrix reproduces graph walks independently of graph seeds."""
    original = GraphStructuredNoise(
        6, 0.45, 3, density=0.6, uniformity=0.3, self_loop_probability=0.25, seed=123
    )
    path = tmp_path / f"transition{suffix}"
    if suffix.lower() == ".json":
        path.write_text(json.dumps(original.transition_matrix), encoding="utf-8-sig")
    elif suffix == ".csv":
        with path.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows(original.transition_matrix)
    else:
        np.save(path, original.transition_matrix)
    loaded = GraphStructuredNoise(
        6,
        0.45,
        3,
        transition_matrix_path=str(path) if suffix == ".JSON" else path,
        topology="ring",
        density=1.0,
        uniformity=1.0,
        self_loop_probability=0.0,
        graph_seed=999,
        seed=123,
    )
    assert loaded.transition_matrix == original.transition_matrix
    assert loaded.effective_transition_matrix == original.effective_transition_matrix
    labels = list(range(6)) * 200
    assert [loaded(label) for label in labels] == [original(label) for label in labels]
    reconfigured = replace(loaded, seed=321)
    assert reconfigured.transition_matrix == original.transition_matrix


def test_external_matrix_is_loaded_once_and_survives_pickle(tmp_path: Path) -> None:
    """Sampling uses the immutable snapshot even if its source file changes or vanishes."""
    path = tmp_path / "transition.json"
    path.write_text("[[0, 1], [1, 0]]", encoding="utf-8")
    scheme = GraphStructuredNoise(2, 1.0, transition_matrix_path=path)
    path.write_text("[[1, 0], [0, 1]]", encoding="utf-8")
    assert scheme(0) == 1
    path.unlink()
    restored = pickle.loads(pickle.dumps(scheme))
    assert restored.transition_matrix == ((0.0, 1.0), (1.0, 0.0))
    assert restored(1) == scheme(1) == 0


def test_external_matrix_path_is_relative_to_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative paths use the caller's working directory, including string configuration."""
    (tmp_path / "transition.json").write_text("[[0, 1], [1, 0]]", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    scheme = GraphStructuredNoise(2, 1.0, transition_matrix_path="transition.json")
    assert scheme(0) == 1


def test_graph_and_external_path_are_mutually_exclusive(tmp_path: Path) -> None:
    """Ambiguous sources are rejected before attempting any file access."""
    with pytest.raises(ValueError, match="mutually exclusive"):
        GraphStructuredNoise(
            2, 1.0, graph=[[0.0, 1.0], [1.0, 0.0]], transition_matrix_path=tmp_path / "absent.json"
        )


def test_missing_external_matrix_file(tmp_path: Path) -> None:
    """An absent matrix cannot silently fall back to a newly generated graph."""
    with pytest.raises(FileNotFoundError):
        GraphStructuredNoise(2, 0.5, transition_matrix_path=tmp_path / "absent.json")


def test_unsupported_matrix_file_format(tmp_path: Path) -> None:
    """Unrecognized formats fail with the supported extensions listed."""
    with pytest.raises(ValueError, match=r"\.json, \.csv, or \.npy"):
        GraphStructuredNoise(2, 0.5, transition_matrix_path=tmp_path / "transition.txt")


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ('{"matrix": [[0, 1], [1, 0]]}', "two-dimensional"),
        ("0.5", "two-dimensional"),
        ("[0, 1]", "two-dimensional"),
        ("[[0, 1], null]", "two-dimensional"),
        ('[[0, "invalid"], [1, 0]]', "numeric entries"),
        ("[[0, null], [1, 0]]", "numeric entries"),
        ("[]", "rows"),
        ("[[0, 1]]", "rows"),
        ("[[0, 1], [1]]", "length"),
        ("[[0, 1], [0.2, 0.3]]", "sum to 1"),
        ("[[0, 1], [-0.2, 1.2]]", "probabilities"),
        ("[[0, 1], [NaN, 0]]", "finite"),
        ("[[0, 1], [1e999, 0]]", "finite"),
    ],
)
def test_invalid_external_json_matrix(tmp_path: Path, contents: str, message: str) -> None:
    """Loaded matrices obey the same shape, numeric, and stochastic constraints as graph."""
    path = tmp_path / "transition.json"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        GraphStructuredNoise(2, 0.5, transition_matrix_path=path)


def test_malformed_json_matrix(tmp_path: Path) -> None:
    """Invalid JSON syntax reports the parse error without generating another graph."""
    path = tmp_path / "transition.json"
    path.write_text("[[0, 1]", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        GraphStructuredNoise(2, 0.5, transition_matrix_path=path)


def test_csv_matrix_requires_numeric_rows_without_header(tmp_path: Path) -> None:
    """CSV column headings are rejected rather than interpreted as probabilities."""
    path = tmp_path / "transition.csv"
    path.write_text("class0,class1\n0,1\n1,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="numeric entries"):
        GraphStructuredNoise(2, 0.5, transition_matrix_path=path)


@pytest.mark.parametrize("kind", ["object", "complex", "vector", "archive"])
def test_npy_matrix_requires_a_numeric_two_dimensional_array(tmp_path: Path, kind: str) -> None:
    """Object payloads, complex values, vectors and archives cannot become transitions."""
    path = tmp_path / "transition.npy"
    with path.open("wb") as stream:
        if kind == "archive":
            np.savez(stream, transitions=np.eye(2))
        elif kind == "vector":
            np.save(stream, np.ones(2))
        else:
            dtype = object if kind == "object" else complex
            np.save(stream, np.eye(2, dtype=dtype))
    with pytest.raises(ValueError):
        GraphStructuredNoise(2, 0.5, transition_matrix_path=path)
