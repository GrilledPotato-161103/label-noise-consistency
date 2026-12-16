# Graph-structured label noise

`GraphStructuredNoise` models classes as states in a directed, weighted graph.
Labels use integer indices `0, ..., num_classes - 1`. Its transition matrix `P`
has source classes on rows and destination classes on columns. An edge
`P[0][1] = 0.3` means a 30% chance of taking `0 -> 1` on **one graph step**.
Every row must contain nonnegative, finite probabilities summing to one.

## Graph configuration

| Parameter | Default | Meaning |
| --- | --- | --- |
| `num_classes` | Required | Number of states, at least 2. |
| `graph` | `None` | Explicit square transition matrix. Arbitrary cycles, self-loops, disconnected components, and absorbing states are supported. When supplied, it determines the graph; generation options do not change its edges or weights. |
| `transition_matrix_path` | `None` | Keyword-only path to a saved `.json`, headerless `.csv`, or numeric `.npy` transition matrix. Mutually exclusive with `graph`. Read once on construction, validated, and copied into immutable storage; generation options do not change the matrix. Relative paths use the current working directory. |
| `topology` | `"random"` | `"random"` generates directed edges; `"ring"` generates `0 -> 1 -> ... -> 0`. |
| `density` | `None` | Target off-diagonal edge density. `None` uses the minimum `1 / (C - 1)`. An explicit density must be between that minimum and 1. The generated edge count is `ceil(density * C * (C - 1))`, at least `C`. A ring requires minimum density. |
| `uniformity` | `1.0` | Outgoing weight uniformity between 0 and 1. `1` gives equal probabilities on existing off-diagonal edges; `0` draws random Dirichlet(1) weights. Intermediate values blend the two. |
| `ensure_connected` | `True` | Generated random graphs start with a shuffled spanning directed cycle, so every class is reachable from every other class. If `False`, each class still has an outgoing edge, but reachability is not guaranteed. |
| `self_loop_probability` | `0.0` | Per-state diagonal probability in generated graphs, in `[0, 1)`. Off-diagonal edges share the remaining probability. Explicit graphs can also contain probability-1 absorbing states. |
| `graph_seed` | `42` | Controls graph topology and weights, independently of label sampling. `None` uses system entropy. |

For a generated graph, density refers to **off-diagonal** edges. Self-loops do
not count toward it. This uses the directed edge denominator `C * (C - 1)` from
the [NetworkX density definition](https://networkx.org/documentation/stable/reference/generated/networkx.classes.function.density.html),
while deliberately excluding diagonal entries. The actual rounded density is
available as `scheme.realized_density`.

Every generated row starts with at least one off-diagonal edge, requiring at
least `C` edges overall. Lower densities are rejected rather than repaired by
silently adding edges. For example, with 3 classes the minimum is `0.5`; with
10 classes it is `1/9`. Default random graphs at minimum density form a shuffled
ring when `ensure_connected=True`. Extra edges are sampled uniformly without
replacement from the remaining directed pairs; this is a graph generator with
a cycle backbone, not an independent-edge random-graph model.

For each row with `d` off-diagonal neighbors, random weights `r` are sampled by
normalizing independent positive exponential draws, equivalent to Dirichlet(1).
Each off-diagonal edge receives:

```text
P[i][j] = (1 - self_loop_probability) * (uniformity / d + (1 - uniformity) * r[j])
P[i][i] = self_loop_probability
```

The [NumPy Dirichlet documentation](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.dirichlet.html)
describes the distribution and its normalized-gamma construction; an exponential
draw is a gamma draw of shape 1. Here `uniformity` is an explicit linear blend,
not the Dirichlet concentration parameter. At zero, weights are random and
typically unequal, rather than guaranteed to concentrate on a single edge.
The implementation needs no NumPy or NetworkX dependency for graph generation.

## Inference configuration

| Parameter | Default | Meaning |
| --- | --- | --- |
| `noise_rate` | Required | Independent probability, in `[0, 1]`, of selecting a dataset entry for a graph walk. `0.4` selects approximately 40% of entries, not an exact quota. |
| `num_propagations` | `1` | Number of edges traversed after selection. A nonnegative integer; `0` gives identity noise. A walk may revisit any state. |
| `seed` | `42` | Controls sample selection and graph walks. `None` uses system entropy. |

With `q = noise_rate` and `k = num_propagations`, the final label transition
matrix is:

```text
T = (1 - q) * I + q * P**k
Pr(final label differs from i | clean label i) = q * (1 - (P**k)[i][i])
```

For a clean class distribution `pi`, the expected fraction of changed labels is
`sum(pi[i] * (1 - T[i][i]))`. Inspect these probabilities without consuming random
state:

```python
scheme.transition_matrix                 # P: immutable tuple of row tuples
scheme.effective_transition_matrix       # T: includes selection and all steps
scheme.expected_noise_rate()             # assumes balanced clean classes
scheme.expected_noise_rate([0.2, 0.3, 0.5])  # for a three-class dataset
```

The selection probability and changed-label probability differ when cycles or
self-loops return a label to its original state. On a deterministic three-state
ring, three propagation steps restore every selected label. Increasing the
propagation count therefore need not increase the final noise rate. Conditioning
on a different final label would change the requested graph probabilities; this
scheme follows the graph directly.

`effective_transition_matrix` computes a dense matrix power on demand with
exponentiation by squaring. It is intended for inspecting classification graphs;
its cost is `O(C**3 * log(k + 1))`. Sampling itself traverses exactly `k` edges per
selected sample using precomputed cumulative probabilities.

## Examples

Generate a CIFAR-10 graph and freeze its sampled labels on a training split:

```python
from src.data.components.label_noise import LabelNoisedDataset
from src.data.components.label_noise.classification import GraphStructuredNoise

scheme = GraphStructuredNoise(
    num_classes=10,
    noise_rate=0.4,
    num_propagations=2,
    density=0.3,
    uniformity=0.6,
    ensure_connected=True,
    self_loop_probability=0.0,
    graph_seed=42,
    seed=123,
)
noisy_train = LabelNoisedDataset(train_dataset, scheme)
```

`train_dataset` is your existing training dataset or subset. The wrapper samples
once per entry and caches the resulting label, so epochs and DataLoader workers
reuse the same corruption. Clean labels and evaluation splits stay untouched.
Do not wrap validation or test data if those labels should remain clean.

Specify an exact weighted graph:

```python
scheme = GraphStructuredNoise(
    num_classes=3,
    noise_rate=1.0,
    num_propagations=1,
    graph=(
        (0.0, 0.3, 0.7),  # 0 -> 1 with probability 0.3; 0 -> 2 with 0.7
        (1.0, 0.0, 0.0),  # 1 -> 0
        (0.0, 1.0, 0.0),  # 2 -> 1
    ),
    seed=123,
)
```

For this graph, setting `noise_rate=0.4` makes the unconditional one-step chance
of `0 -> 1` equal to `0.4 * 0.3 = 0.12`. With multiple steps, final probabilities
come from `T`, not directly from a single edge.

Construct a canonical ring with `topology="ring"` and `density=None`.
Use `density=1.0`, `uniformity=1.0`, `self_loop_probability=0.0`, and
`num_propagations=1` for the same conditional noise distribution as
`RandomFlipNoise` (the seeded sampling sequence is not shared).

Keep `graph_seed` fixed while varying `seed` to compare noisy dataset realizations
on the same graph. Keep `seed` fixed and vary `graph_seed` to compare structures.
Both generators use private state and do not modify Python, NumPy, or PyTorch
global generators. Construct a new scheme to replay from the beginning; reusing
one instance continues its sampling stream. Configuration and graph matrices are
immutable after construction.

## Persist and reload a transition matrix

Save the **one-step** `transition_matrix` with full floating-point precision,
then supply its path to another scheme:

```python
import json
from pathlib import Path

matrix_path = Path("transition_matrix.json")
original = GraphStructuredNoise(
    num_classes=10,
    noise_rate=0.4,
    num_propagations=2,
    density=0.3,
    uniformity=0.6,
    graph_seed=42,
    seed=123,
)
matrix_path.write_text(json.dumps(original.transition_matrix), encoding="utf-8")

replayed = GraphStructuredNoise(
    num_classes=10,
    noise_rate=0.4,
    num_propagations=2,
    transition_matrix_path=matrix_path,  # a string path also works in Hydra config
    seed=123,
)
```

A JSON file contains just an array of rows, such as `[[0, 1], [1, 0]]`.
For NumPy use `np.save("transition.npy", original.transition_matrix)` and pass
`transition_matrix_path="transition.npy"`. NumPy files are loaded with pickle
disabled. For CSV, write numeric rows with `csv.writer(...).writerows(...)`;
include neither headings nor a class-index column. Preserve float64 precision
when exporting: rounding weights can change transition probabilities or make
row sums invalid.

The matrix freezes graph topology and weights independently of `graph_seed` or
changes to the graph generator. To reproduce the sampled dataset labels, keep
`num_classes`, class-index ordering, `noise_rate`, `num_propagations`, `seed`, and
the ordered sequence of input labels unchanged. Use a fresh scheme and the same
Python runtime for replay. Loading a matrix starts a new sampling stream; it
does not restore a partially consumed generator. Record these settings alongside
the matrix in the experiment configuration.

Save `transition_matrix`, rather than `effective_transition_matrix`, because
loading treats the saved probabilities as one-step edges and applies selection
and propagation again. Changes to or removal of the source file after construction
do not alter an existing scheme. Missing files, unsupported extensions, malformed
matrices, or simultaneous `graph` and `transition_matrix_path` arguments raise
errors rather than falling back to a generated graph.

Run checks from the repository root:

```powershell
conda run --no-capture-output --prefix ./venv python -m pytest tests/test_graph_structured_noise.py tests/test_label_noise.py
```
