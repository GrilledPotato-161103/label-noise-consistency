"""Import completed local epochs and publish live epoch plots through WandbLogger."""

import json
import math
from pathlib import Path
from typing import Any

from lightning import Callback, LightningModule, Trainer
from lightning.pytorch.loggers import WandbLogger

EPOCH_METRICS = {
    "val/acc": "epoch/validation_accuracy",
    "val/loss": "epoch/validation_loss",
    "train/upper_loss_epoch": "epoch/training_upper_loss",
    "train/lower_loss_epoch": "epoch/training_lower_loss",
    "correction/corrected_accuracy": "epoch/correction_accuracy",
    "correction/accuracy_gain": "epoch/correction_accuracy_gain",
    "correction/correction_precision": "epoch/correction_precision",
    "correction/correction_recall": "epoch/correction_recall",
    "correction/noisy_accuracy": "epoch/observed_label_accuracy",
    "correction/clean_retention": "epoch/clean_label_retention",
}


class WandbArtifactHistory(Callback):
    """Backfill only checkpoint-completed epochs, then log one-based epoch plots.

    An explicit W&B run ID is supplied by the logger configuration. Its summary
    tracks the last published epoch to avoid duplicating history on restarts.
    Existing training metrics continue through Lightning's standard logger.
    """

    def __init__(self, output_dir: str) -> None:
        self.directory = Path(output_dir)

    @staticmethod
    def _logger(trainer: Trainer) -> WandbLogger:
        for logger in trainer.loggers:
            if isinstance(logger, WandbLogger):
                return logger
        raise RuntimeError("WandbArtifactHistory requires a WandbLogger.")

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        run = self._logger(trainer).experiment
        run.define_metric("epoch_1based")
        run.define_metric("epoch/*", step_metric="epoch_1based")
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "wandb_run.json").write_text(
            json.dumps(
                {"id": run.id, "url": run.url, "entity": run.entity, "project": run.project},
                indent=2,
            ),
            encoding="utf-8",
        )

    @staticmethod
    def _log_epoch(logger: WandbLogger, row: dict[str, Any], step: int, historical: bool) -> None:
        epoch = int(row["epoch"])
        metrics = {
            EPOCH_METRICS[key]: float(value)
            for key, value in row.items()
            if key in EPOCH_METRICS and math.isfinite(float(value))
        }
        metrics["epoch_1based"] = float(epoch)
        if historical:
            metrics.update(
                {
                    key: float(value)
                    for key, value in row.items()
                    if key in EPOCH_METRICS and math.isfinite(float(value))
                }
            )
            metrics["epoch"] = float(epoch - 1)
        logger.log_metrics(metrics, step=step)
        logger.experiment.summary["history/logged_through_epoch"] = epoch

    def on_train_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Loop counters are restored here, so failed or future epochs are excluded."""
        logger = self._logger(trainer)
        run = logger.experiment
        run.config.update(
            {
                "continuation_target_epochs": trainer.max_epochs,
                "continued_from_epoch": trainer.current_epoch,
            },
            allow_val_change=True,
        )
        path = self.directory / "epoch_progress.jsonl"
        if not path.exists():
            return
        already = int(run.summary.get("history/logged_through_epoch", 0))
        # Latest occurrence wins if an interrupted epoch was replayed.
        rows = {
            int(row["epoch"]): row
            for row in (
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        }
        imported = 0
        for epoch, row in sorted(rows.items()):
            if not already < epoch <= trainer.current_epoch:
                continue
            correction_path = self.directory / "label_correction" / f"epoch_{epoch-1:04d}.json"
            if correction_path.exists():
                correction = json.loads(correction_path.read_text(encoding="utf-8"))["metrics"]
                row.update({f"correction/{key}": value for key, value in correction.items()})
            self._log_epoch(
                logger, row, step=epoch * int(trainer.num_training_batches) - 1, historical=True
            )
            imported += 1
        run.summary["history/imported_epochs"] = (
            int(run.summary.get("history/imported_epochs", 0)) + imported
        )
        print(f"W&B history: imported {imported} completed epochs; run {run.url}", flush=True)

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        row = {
            key: float(value)
            for key, value in trainer.callback_metrics.items()
            if key in EPOCH_METRICS
        }
        row["epoch"] = trainer.current_epoch + 1
        self._log_epoch(
            self._logger(trainer), row, max(0, trainer.global_step - 1), historical=False
        )
