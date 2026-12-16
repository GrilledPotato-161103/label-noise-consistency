"""Independent equation checks and real Lightning smoke tests for EBOMLC."""

import copy
import json
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import Mock

import pytest
import torch
from lightning import Trainer, seed_everything
from lightning.pytorch.loggers import CSVLogger
from PIL import Image
from torch import Tensor, nn

from src.data.components.label_noise.classification import (
    GraphStructuredNoise,
    RandomFlipNoise,
)
from src.data.datamodule.cifar10 import CIFAR10DataModule
from src.data.datamodule.ebomlc import EBOMLCDataModule
from src.data.datamodule.synthetic import SyntheticImageDataModule
from src.models.components.label_correction import (
    LabelCorrectionNetwork,
    TinyImageClassifier,
)
from src.models.ebomlc_module import EBOMLCLitModule
from src.optim.ebomlc import EBOMLC
from src.utils.loggers.ebomlc import EBOMLCLogger


@pytest.fixture(scope="module", autouse=True)
def torch_threads() -> Iterator[None]:
    """Keep tiny CPU smoke tests from oversubscribing the workstation."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("xi", [0.0, 0.5])
def test_update_matches_paper_equations_without_hypergradients(xi: float) -> None:
    """A coupled quadratic exposes the main-only dot product and both descent signs."""
    main = nn.Parameter(torch.tensor(2.0, dtype=torch.float64))
    meta = nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
    optimizer = EBOMLC(
        [main],
        [meta],
        lr=0.1,
        meta_lr=0.02,
        inner_lr=0.1,
        momentum=0.0,
        weight_decay=0.0,
        meta_update="sgd",
        xi=xi,
    )
    visited = []

    def upper() -> Tensor:
        return 0.5 * ((main - 3) ** 2 + (meta + 0.5) ** 2)

    def lower() -> Tensor:
        visited.append(main.item())
        return 0.5 * (main - meta) ** 2

    q_main, q_meta = 0.15, -0.15
    norm_sq = q_main**2 + q_meta**2
    coefficient = xi * max((0.25 * norm_sq - (-1.0 * q_main)) / (norm_sq + 1e-8), 0)
    main_direction = -1 + coefficient * q_main
    meta_direction = 1 + coefficient * q_meta
    result = optimizer.step(upper, lower_closure=lower)
    assert visited == pytest.approx([2.0, 1.85])
    assert result.item() == pytest.approx(1.0)
    assert main.item() == pytest.approx(2.0 - 0.1 * main_direction)
    assert meta.item() == pytest.approx(0.5 - 0.02 * meta_direction)
    assert optimizer.last_step["beta"].item() == pytest.approx(coefficient)
    assert main.grad.grad_fn is None
    assert meta.grad.grad_fn is None


@pytest.mark.parametrize("amsgrad", [False, True])
def test_zero_barrier_matches_native_sgd_and_adam(amsgrad: bool) -> None:
    """With xi=0, outer momentum, weight decay, Adam and AMSGrad match PyTorch."""
    main = nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float64))
    meta = nn.Parameter(torch.tensor([-1.0, 0.5], dtype=torch.float64))
    expected_main = nn.Parameter(main.detach().clone())
    expected_meta = nn.Parameter(meta.detach().clone())
    optimizer = EBOMLC([main], [meta], xi=0.0, weight_decay=0.03, amsgrad=amsgrad)
    sgd = torch.optim.SGD([expected_main], lr=0.1, momentum=0.9, weight_decay=0.03)
    adam = torch.optim.Adam([expected_meta], lr=3e-4, amsgrad=amsgrad)
    for _ in range(4):
        optimizer.step(
            lambda: 0.5 * ((main - 3).square().sum() + (meta + 0.3).square().sum()),
            lower_closure=lambda: (main - meta).square().mean(),
        )
        sgd.zero_grad()
        adam.zero_grad()
        expected_loss = 0.5 * (
            (expected_main - 3).square().sum() + (expected_meta + 0.3).square().sum()
        )
        expected_loss.backward()
        sgd.step()
        adam.step()
        torch.testing.assert_close(main, expected_main, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(meta, expected_meta, rtol=1e-12, atol=1e-12)


def test_optimizer_checkpoint_replays_momentum_and_adam() -> None:
    """Native state_dict restores both parameter groups and all adaptive state."""
    main = nn.Parameter(torch.tensor(2.0))
    meta = nn.Parameter(torch.tensor(0.5))
    first = EBOMLC([main], [meta])

    def step(optimizer: EBOMLC, w: Tensor, a: Tensor) -> None:
        optimizer.step(
            lambda: (w - 3).square() + (a + 0.5).square(),
            lower_closure=lambda: (w - a).square(),
        )

    step(first, main, meta)
    restored_main = nn.Parameter(main.detach().clone())
    restored_meta = nn.Parameter(meta.detach().clone())
    restored = EBOMLC([restored_main], [restored_meta], lr=0.001)
    restored.load_state_dict(copy.deepcopy(first.state_dict()))
    for _ in range(3):
        step(first, main, meta)
        step(restored, restored_main, restored_meta)
        torch.testing.assert_close(main, restored_main, rtol=0, atol=0)
        torch.testing.assert_close(meta, restored_meta, rtol=0, atol=0)
    assert restored.state[restored_meta]["step"] == 4
    assert restored.param_groups[0]["lr"] == 0.1


def test_lookahead_restores_parameters_when_closure_fails() -> None:
    """An exception cannot leave the main network at temporary lookahead weights."""
    main = nn.Parameter(torch.tensor(2.0))
    meta = nn.Parameter(torch.tensor(0.5))
    optimizer = EBOMLC([main], [meta])
    calls = 0

    def lower() -> Tensor:
        nonlocal calls
        calls += 1
        if calls == 2:
            assert main.item() != 2.0
            raise RuntimeError("lookahead failed")
        return (main - meta).square()

    with pytest.raises(RuntimeError, match="lookahead failed"):
        optimizer.step(lambda: main.square() + meta.square(), lower_closure=lower)
    assert main.item() == 2.0
    assert meta.item() == 0.5
    assert len(optimizer.state) == 0


def test_lookahead_replays_torch_randomness_and_skips_unused_parameters() -> None:
    """Stochastic evaluations share randomness and unused parameters do not decay."""
    main = nn.Parameter(torch.tensor(2.0))
    unused = nn.Parameter(torch.tensor(9.0))
    meta = nn.Parameter(torch.tensor(0.5))
    optimizer = EBOMLC([main, unused], [meta], weight_decay=0.1)
    draws = []

    def lower() -> Tensor:
        value = torch.rand(())
        draws.append(value.item())
        return (main - meta * value).square()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        expected = torch.rand(2)
        torch.manual_seed(123)
        optimizer.step(lambda: main.square() + meta.square(), lower_closure=lower)
        assert draws == [expected[0].item(), expected[0].item()]
        assert torch.rand(()).item() == expected[1].item()
    assert unused.item() == 9.0
    assert unused.grad is None
    assert unused not in optimizer.state


@pytest.mark.parametrize(
    "name,value",
    [
        ("lr", 0.0),
        ("meta_lr", float("nan")),
        ("eps", 0.0),
        ("inner_lr", -1.0),
        ("delta", -1.0),
        ("weight_decay", float("inf")),
        ("xi", 1.1),
        ("momentum", 1.0),
        ("betas", (0.9, 1.0)),
        ("meta_update", "invalid"),
    ],
)
def test_invalid_optimizer_settings(name: str, value: Any) -> None:
    """Invalid optimizer configurations fail before any training starts."""
    with pytest.raises(ValueError):
        EBOMLC([nn.Parameter(torch.ones(1))], [nn.Parameter(torch.ones(1))], **{name: value})


def test_invalid_parameter_groups_and_losses() -> None:
    """Groups are disjoint and closures return finite scalar differentiable tensors."""
    main = nn.Parameter(torch.tensor(1.0))
    meta = nn.Parameter(torch.tensor(2.0))
    with pytest.raises(ValueError, match="disjoint"):
        EBOMLC([main], [main])
    with pytest.raises(ValueError, match="trainable"):
        EBOMLC([], [meta])
    optimizer = EBOMLC([main], [meta])
    with pytest.raises(ValueError, match="closures"):
        optimizer.step()
    with pytest.raises(TypeError, match="tensors"):
        optimizer.step(lambda: 1.0, lower_closure=lambda: main * meta)
    with pytest.raises(ValueError, match="finite scalar"):
        optimizer.step(lambda: main * float("nan"), lower_closure=lambda: main * meta)
    with pytest.raises(ValueError, match="finite scalar"):
        optimizer.step(lambda: main.repeat(2), lower_closure=lambda: main * meta)


def test_correction_metrics_are_sample_weighted_and_handle_undefined_ratios() -> None:
    """Repair precision/recall distinguish successful repairs from damage to clean labels."""
    logger = EBOMLCLogger(3)
    assert all(value == 0 for value in logger.compute().values())
    logger.update(torch.tensor([0, 1]), torch.tensor([0, 2]), torch.tensor([0, 1]))
    logger.update(torch.tensor([2, 0, 1]), torch.tensor([1, 0, 1]), torch.tensor([1, 2, 1]))
    metrics = logger.compute()
    assert metrics["samples"] == 5
    assert metrics["noise_rate"] == 0.4
    assert metrics["noisy_accuracy"] == 0.6
    assert metrics["corrected_accuracy"] == 0.6
    assert metrics["accuracy_gain"] == 0.0
    assert metrics["correction_precision"] == 0.5
    assert metrics["correction_recall"] == 0.5
    assert metrics["clean_retention"] == 2 / 3
    assert metrics["false_correction_rate"] == 1 / 3
    assert logger.confusion.tolist() == [[1, 0, 1], [0, 2, 0], [0, 1, 0]]
    clean = EBOMLCLogger(2)
    clean.update(torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([0, 1]))
    assert clean.compute()["correction_recall"] == 0
    assert clean.compute()["correction_precision"] == 0
    clean.on_train_batch_end(None, None, None, None, 0)


@pytest.mark.parametrize("case", ["shape", "dtype", "range"])
def test_invalid_diagnostic_labels(case: str) -> None:
    """Metrics never silently truncate fractional labels or broadcast mismatched batches."""
    labels = torch.tensor([0, 1])
    invalid = {"shape": labels[:1], "dtype": labels.float(), "range": labels + 2}[case]
    with pytest.raises((ValueError, TypeError)):
        EBOMLCLogger(2).update(labels, labels, invalid)


def make_model(
    num_classes: int = 3,
    input_size: int = 192,
    channels: int = 3,
    mode: Literal["probabilities", "reference_logits"] = "probabilities",
) -> EBOMLCLitModule:
    """Build small real modules using the same architecture contracts as Hydra config."""
    return EBOMLCLitModule(
        net=TinyImageClassifier(num_classes, channels=channels, width=2),
        meta_net=LabelCorrectionNetwork(input_size, num_classes, embedding_dim=4, hidden_dim=8),
        num_classes=num_classes,
        upper_loss_mode=mode,
        optimizer=partial(EBOMLC, lr=0.05, meta_lr=0.001),
    )


@pytest.mark.parametrize("mode", ["probabilities", "reference_logits"])
def test_oracle_labels_do_not_enter_training_and_features_remain_frozen(
    mode: Literal["probabilities", "reference_logits"],
) -> None:
    """Changing hidden ground truth changes diagnostics but cannot change learned updates."""
    first = make_model(mode=mode)
    first.net = nn.Sequential(nn.Flatten(), nn.BatchNorm1d(192), nn.Linear(192, 3))
    first.feature_extractor = nn.Flatten().requires_grad_(False)
    second = copy.deepcopy(first)
    for model in (first, second):
        raw = model.configure_optimizers()
        handle = SimpleNamespace(optimizer=raw, step=raw.step, zero_grad=raw.zero_grad)
        model.optimizers = Mock(return_value=handle)
        model.log = Mock()
    clean = (torch.randn(4, 3, 8, 8), torch.tensor([0, 1, 2, 0]))
    noisy = (torch.randn(4, 3, 8, 8), torch.tensor([1, 1, 0, 2]))
    rng = torch.random.get_rng_state()
    outputs = first.training_step({"clean": clean, "noisy": (*noisy, torch.zeros(4).long())}, 0)
    torch.random.set_rng_state(rng)
    other = second.training_step({"clean": clean, "noisy": (*noisy, torch.ones(4).long())}, 0)
    assert not torch.equal(outputs["clean_labels"], other["clean_labels"])
    for left, right in zip(first.parameters(), second.parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert not first.feature_extractor.training
    assert first.net[1].num_batches_tracked.item() == 2


@pytest.mark.parametrize("noise_kind", ["graph", "random"])
@pytest.mark.parametrize(
    "accelerator",
    [
        "cpu",
        pytest.param(
            "gpu",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_lightning_noisy_datamodule_smoke(
    tmp_path: Path, noise_kind: str, accelerator: str
) -> None:
    """Real fit/validate/test loops update both models and persist correction reports."""
    seed_everything(42, workers=True)
    base = SyntheticImageDataModule(
        3, image_size=(3, 8, 8), train_size=32, val_size=8, test_size=8
    )
    scheme = (
        GraphStructuredNoise(3, 0.5, topology="ring")
        if noise_kind == "graph"
        else RandomFlipNoise(3, 0.5)
    )
    datamodule = EBOMLCDataModule(base, scheme, clean_fraction=0.25)
    model = make_model()
    main_before = [parameter.detach().clone() for parameter in model.net.parameters()]
    meta_before = [parameter.detach().clone() for parameter in model.meta_net.parameters()]
    correction_logger = EBOMLCLogger(3, output_dir=tmp_path / "corrections")
    trainer = Trainer(
        default_root_dir=tmp_path,
        accelerator=accelerator,
        devices=1,
        max_epochs=1,
        limit_train_batches=2,
        limit_val_batches=1,
        limit_test_batches=1,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=CSVLogger(tmp_path, name="smoke"),
        callbacks=[correction_logger],
        log_every_n_steps=1,
    )
    trainer.fit(model, datamodule=datamodule)
    assert trainer.global_step == 2
    assert any(
        not torch.equal(before.to(after.device), after)
        for before, after in zip(main_before, model.net.parameters())
    )
    assert any(
        not torch.equal(before.to(after.device), after)
        for before, after in zip(meta_before, model.meta_net.parameters())
    )
    assert not set(datamodule.clean_train.indices) & set(datamodule.noisy_train.dataset.indices)
    assert len(datamodule.clean_train) + len(datamodule.noisy_train) == 32
    assert correction_logger.last_metrics["samples"] == 16
    report = json.loads((tmp_path / "corrections/epoch_0000.json").read_text())
    assert sum(map(sum, report["confusion_counts"])) == 16
    assert all(torch.isfinite(torch.tensor(value)) for value in report["metrics"].values())
    assert "correction/corrected_accuracy" in trainer.callback_metrics
    assert "val/acc" in trainer.callback_metrics
    trainer.test(model, datamodule=datamodule)
    assert "test/acc" in trainer.callback_metrics
    assert list(tmp_path.rglob("metrics.csv"))


def test_datamodule_clean_split_is_reproducible_and_noise_is_fixed() -> None:
    """Only non-anchor training data is corrupted; repeated setup preserves its realization."""
    modules = [
        EBOMLCDataModule(
            SyntheticImageDataModule(3, train_size=20),
            RandomFlipNoise(3, 1.0),
            clean_fraction=0.25,
        )
        for _ in range(2)
    ]
    for module in modules:
        with pytest.raises(RuntimeError, match="setup"):
            module.train_dataloader()
        module.prepare_data()
        module.setup("fit")
        assert module.num_classes == 3
        assert all(
            clean != noisy
            for clean, noisy in zip(
                module.noisy_train.clean_labels, module.noisy_train.noisy_labels
            )
        )
        previous = module.noisy_train
        module.setup("fit")
        assert module.noisy_train is previous
        module.teardown("fit")
    assert modules[0].clean_train.indices == modules[1].clean_train.indices
    assert modules[0].noisy_train.noisy_labels == modules[1].noisy_train.noisy_labels


def test_frozen_feature_network_and_unobserved_clean_labels() -> None:
    """A supplied feature model stays frozen and unknown oracle labels remain optional."""
    features = nn.Sequential(nn.Flatten(), nn.Linear(192, 4), nn.BatchNorm1d(4))
    model = EBOMLCLitModule(
        TinyImageClassifier(3, width=2),
        LabelCorrectionNetwork(4, 3, hidden_dim=8),
        num_classes=3,
        feature_extractor=features,
    )
    assert not any(parameter.requires_grad for parameter in features.parameters())
    model.train()
    initial = copy.deepcopy(features.state_dict())
    raw = model.configure_optimizers()
    model.optimizers = Mock(
        return_value=SimpleNamespace(optimizer=raw, step=raw.step, zero_grad=raw.zero_grad)
    )
    model.log = Mock()
    batch = (torch.randn(4, 3, 8, 8), torch.tensor([0, 1, 2, 0]))
    outputs = model.training_step({"clean": batch, "noisy": batch}, 0)
    assert "clean_labels" not in outputs
    for key, value in features.state_dict().items():
        torch.testing.assert_close(value, initial[key], rtol=0, atol=0)
    probabilities = model.predict_step(batch, 0)
    torch.testing.assert_close(probabilities.sum(dim=1), torch.ones(4))


@pytest.mark.parametrize("failure", ["shape", "negative", "sum"])
def test_invalid_correction_distributions(failure: str) -> None:
    """Meta networks returning logits or malformed distributions fail clearly."""
    model = make_model()
    values = {
        "shape": torch.ones(4, 2),
        "negative": torch.tensor([[-0.1, 0.5, 0.6]]).repeat(4, 1),
        "sum": torch.ones(4, 3),
    }[failure]
    model.meta_net.forward = Mock(return_value=values)
    with pytest.raises(ValueError, match="meta_net"):
        model._correct(torch.randn(4, 192), torch.zeros(4).long())


def test_nonfinite_and_sparse_gradients_do_not_update_weights() -> None:
    """A finite loss with an undefined derivative is rejected, as are sparse gradients."""
    main = nn.Parameter(torch.tensor(0.0))
    meta = nn.Parameter(torch.tensor(1.0))
    optimizer = EBOMLC([main], [meta])
    with pytest.raises(ValueError, match="non-finite gradients"):
        optimizer.step(
            lambda: main.sqrt() + meta.square(), lower_closure=lambda: (main - meta).square()
        )
    assert main.item() == 0.0
    assert meta.item() == 1.0
    embedding = nn.Embedding(3, 2, sparse=True)
    sparse = EBOMLC(embedding.parameters(), [meta])
    with pytest.raises(RuntimeError, match="sparse"):
        sparse.step(
            lambda: embedding(torch.tensor([0])).sum() + meta, lower_closure=lambda: meta.square()
        )


def test_unsupported_parameter_dtypes_and_devices() -> None:
    """The native optimizer guards its real-valued single-device contract."""
    main = nn.Parameter(torch.ones(1))
    with pytest.raises(ValueError, match="same device"):
        EBOMLC([main], [nn.Parameter(torch.empty(1, device="meta"))])
    with pytest.raises(ValueError, match="real floating"):
        EBOMLC([main], [nn.Parameter(torch.ones(1, dtype=torch.complex64))])


@pytest.mark.parametrize("fraction", [0.0, 1.0, float("nan")])
def test_invalid_clean_anchor_fraction(fraction: float) -> None:
    """Clean and noisy training partitions must both be possible."""
    with pytest.raises(ValueError, match="clean_fraction"):
        EBOMLCDataModule(
            SyntheticImageDataModule(), RandomFlipNoise(10, 0.5), clean_fraction=fraction
        )


def test_logger_without_oracle_labels_does_not_write_accuracy(tmp_path: Path) -> None:
    """Unknown clean labels produce no fictitious correction-accuracy report."""
    callback = EBOMLCLogger(3, tmp_path)
    trainer = Mock()
    trainer.strategy.reduce.side_effect = lambda tensor, **kwargs: tensor
    module = Mock()
    callback.on_train_batch_end(trainer, module, {"noisy_labels": torch.tensor([0])}, None, 0)
    callback.on_train_epoch_end(trainer, module)
    module.log_dict.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_zero_constraint_gradient_is_finite() -> None:
    """A locally linear lower loss has no gradient difference and needs no barrier step."""
    main = nn.Parameter(torch.tensor(2.0))
    meta = nn.Parameter(torch.tensor(1.0))
    optimizer = EBOMLC([main], [meta], momentum=0.0, weight_decay=0.0, meta_update="sgd")
    optimizer.step(lambda: main.square() + meta.square(), lower_closure=lambda: main + 2 * meta)
    assert optimizer.last_step["q_norm_sq"].item() == 0.0
    assert optimizer.last_step["beta"].item() == 0.0
    assert torch.isfinite(main) and torch.isfinite(meta)


def test_large_finite_float32_gradients_have_finite_barrier() -> None:
    """A finite gradient difference near 1e29 must not overflow its squared norm."""
    main = nn.Parameter(torch.tensor(1e-10))
    meta = nn.Parameter(torch.tensor(1e-10))
    optimizer = EBOMLC(
        [main],
        [meta],
        lr=1e-10,
        meta_lr=1e-30,
        inner_lr=0.1,
        momentum=0,
        weight_decay=0,
        meta_update="sgd",
    )
    optimizer.step(lambda: main + meta, lower_closure=lambda: 1e20 * main * meta)
    assert optimizer.last_step["q_norm_sq"] > torch.finfo(torch.float32).max
    assert optimizer.last_step["q_norm_sq"].isfinite()
    assert optimizer.last_step["beta"].item() == pytest.approx(0.125)
    assert torch.isfinite(main) and torch.isfinite(meta)


def test_gradient_bound_applies_to_lookahead_and_outer_groups() -> None:
    """Large finite closure gradients cannot create an unbounded temporary or final step."""
    main = nn.Parameter(torch.tensor(1e-10))
    meta = nn.Parameter(torch.tensor(1e-10))
    optimizer = EBOMLC(
        [main], [meta], lr=0.1, inner_lr=0.1, max_grad_norm=5, momentum=0, weight_decay=0
    )
    visited = []

    def lower() -> Tensor:
        visited.append(main.item())
        return 1e20 * main * meta

    optimizer.step(lambda: main + meta, lower_closure=lower)
    assert abs(visited[1] - visited[0]) <= 0.500001
    assert main.grad.norm() <= 5.000001 and meta.grad.norm() <= 5.000001
    assert torch.isfinite(main) and torch.isfinite(meta)
    assert torch.isfinite(optimizer.state[meta]["exp_avg_sq"]).all()


@pytest.mark.parametrize("limit", [0, -1, float("inf"), float("nan")])
def test_invalid_gradient_bound(limit: float) -> None:
    with pytest.raises(ValueError, match="max_grad_norm"):
        EBOMLC([nn.Parameter(torch.ones(1))], [nn.Parameter(torch.ones(1))], max_grad_norm=limit)


def test_cifar_datamodule_with_fixed_noise_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the actual CIFAR10 adapters using tiny offline PIL sources."""

    class OfflineCIFAR:
        def __init__(self, root: str, train: bool, download: bool) -> None:
            self.size = 32 if train else 16

        def __len__(self) -> int:
            return self.size

        def __getitem__(self, index: int) -> tuple[Image.Image, int]:
            return Image.new("RGB", (32, 32), color=(index, 50, 100)), index % 10

    monkeypatch.setattr("src.data.components.datasets.cifar10.CIFAR10", OfflineCIFAR)
    source = CIFAR10DataModule(train_val_split=(24, 8), batch_size=8)
    data = EBOMLCDataModule(source, RandomFlipNoise(10, 1.0), clean_fraction=0.25)
    model = make_model(num_classes=10, input_size=3072)
    callback = EBOMLCLogger(10, tmp_path)
    trainer = Trainer(
        accelerator="cpu",
        fast_dev_run=True,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[callback],
        default_root_dir=tmp_path,
    )
    trainer.fit(model, datamodule=data)
    assert trainer.global_step == 1
    assert callback.last_metrics["noise_rate"] == 1.0
    assert (tmp_path / "epoch_0000.json").exists()
