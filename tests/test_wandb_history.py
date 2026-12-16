"""Check checkpoint-bounded history import and consistent W&B epoch axes."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
from hydra import compose, initialize
from lightning import Trainer
from lightning.pytorch.loggers import WandbLogger

from src.utils.loggers.wandb_history import WandbArtifactHistory


def setup_logger() -> tuple[Any, Any, Trainer]:
    """Provide a W&B interface without contacting a remote account in unit tests."""
    run = SimpleNamespace(
        id="test-run",
        url="https://wandb.ai/test/project/runs/test-run",
        entity="test",
        project="project",
        summary={},
        config=Mock(),
        define_metric=Mock(),
    )
    logger = Mock(spec=WandbLogger)
    logger.experiment = run
    trainer = cast(
        Trainer,
        SimpleNamespace(
            loggers=[logger],
            current_epoch=2,
            max_epochs=200,
            num_training_batches=5,
            global_step=10,
            callback_metrics={},
        ),
    )
    return run, logger, trainer


def test_completed_history_import_and_epoch_axes(tmp_path: Path) -> None:
    run, logger, trainer = setup_logger()
    rows = [
        {"epoch": 1, "val/acc": 0.2, "train/lower_loss_epoch": 2.3},
        {"epoch": 2, "val/acc": 0.3},
        {"epoch": 2, "val/acc": 0.4},
        {"epoch": 3, "val/acc": 0.9},  # Not covered by the restored checkpoint.
    ]
    (tmp_path / "epoch_progress.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )
    correction = tmp_path / "label_correction"
    correction.mkdir()
    (correction / "epoch_0001.json").write_text(
        json.dumps(
            {
                "metrics": {"correction_recall": 0.15, "clean_retention": 0.8},
            }
        ),
        encoding="utf-8",
    )
    callback = WandbArtifactHistory(str(tmp_path))
    callback.on_fit_start(trainer, Mock())
    assert json.loads((tmp_path / "wandb_run.json").read_text())["url"] == run.url
    run.define_metric.assert_any_call("epoch/*", step_metric="epoch_1based")
    callback.on_train_start(trainer, Mock())
    calls = logger.log_metrics.call_args_list
    assert len(calls) == 2
    assert calls[0].kwargs["step"] == 4 and calls[1].kwargs["step"] == 9
    latest = calls[1].args[0]
    assert latest["epoch/validation_accuracy"] == latest["val/acc"] == 0.4
    assert latest["epoch_1based"] == 2 and latest["epoch"] == 1
    assert latest["epoch/correction_recall"] == 0.15
    assert run.summary["history/logged_through_epoch"] == 2
    assert run.summary["history/imported_epochs"] == 2
    callback.on_train_start(trainer, Mock())
    assert logger.log_metrics.call_count == 2  # No duplicate import on restart.


def test_live_epoch_logging(tmp_path: Path) -> None:
    run, logger, trainer = setup_logger()
    cast(Any, trainer).callback_metrics = {
        "val/acc": 0.5,
        "val/loss": 1.2,
        "correction/corrected_accuracy": 0.6,
        "unrelated": 123,
    }
    callback = WandbArtifactHistory(str(tmp_path))
    callback.on_train_epoch_end(trainer, Mock())
    logged = logger.log_metrics.call_args.args[0]
    assert logged["epoch_1based"] == 3
    assert logged["epoch/validation_accuracy"] == 0.5
    assert logged["epoch/correction_accuracy"] == 0.6
    assert "unrelated" not in logged and "val/acc" not in logged
    assert run.summary["history/logged_through_epoch"] == 3


def test_missing_history_and_nonfinite_values(tmp_path: Path) -> None:
    _, logger, trainer = setup_logger()
    callback = WandbArtifactHistory(str(tmp_path))
    callback.on_train_start(trainer, Mock())
    logger.log_metrics.assert_not_called()
    callback._log_epoch(logger, {"epoch": 1, "val/acc": float("nan")}, step=4, historical=True)
    assert logger.log_metrics.call_args.args[0] == {"epoch_1based": 1, "epoch": 0}


def test_requires_wandb_backend(tmp_path: Path) -> None:
    trainer = cast(Trainer, SimpleNamespace(loggers=[Mock()]))
    with pytest.raises(RuntimeError, match="requires a WandbLogger"):
        WandbArtifactHistory(str(tmp_path)).on_fit_start(trainer, Mock())


def test_wandb_continuation_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))
    monkeypatch.setenv("WANDB_RUN_ID", "test-id")
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train", overrides=["experiment=ebomlc_mesh_wandb"])
    assert cfg.trainer.min_epochs == cfg.trainer.max_epochs == 200
    assert cfg.logger.wandb.id == "test-id" and not cfg.logger.wandb.offline
    assert "csv" in cfg.logger and not cfg.logger.wandb.log_model
    assert cfg.model.optimizer.max_grad_norm == 5 and cfg.model.optimizer.lr == 0.01
    assert cfg.callbacks.wandb_history._target_.endswith("WandbArtifactHistory")
