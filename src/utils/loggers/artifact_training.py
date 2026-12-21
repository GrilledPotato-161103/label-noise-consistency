"""Provenance, local progress, and clean-test reports for artifact EBOMLC runs."""

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from lightning import Callback, LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint

from src.data.datamodule.ebomlc import EBOMLCCIFAR10DataModule


class ArtifactTrainingReport(Callback):
    """Record disjoint splits, checkpoint selection, and a full clean-test confusion matrix."""

    def __init__(self, output_dir: str) -> None:
        self.directory = Path(output_dir)
        self.start_time = 0.0
        self.epoch_time = 0.0
        self.test_labels: list[torch.Tensor] = []
        self.test_predictions: list[torch.Tensor] = []
        self.completed_epochs = 0

    def _write_status(self, status: str, **details: Any) -> None:
        report = {
            "status": status,
            "pid": os.getpid(),
            "completed_epochs": self.completed_epochs,
            **details,
        }
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = self.directory / "run_status.pending.json"
        temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
        temporary.replace(self.directory / "run_status.json")

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        dm = cast(EBOMLCCIFAR10DataModule, cast(Any, trainer).datamodule)
        self.directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.directory / "split_indices.npz", **cast(dict[str, Any], dm.split_indices)
        )
        metadata = {
            **dm.metadata,
            "requested_epochs": trainer.max_epochs,
            "classifier": type(pl_module.net).__name__,
            "correction_features": dm.metadata.get(
                "correction_features", "flattened normalized image pixels"
            ),
            "device": str(pl_module.device),
            "precision": str(trainer.precision),
            "checkpoint_selection": "highest clean validation accuracy; test set not used for selection",
            "versions": {"python": platform.python_version(), "torch": torch.__version__},
            "resume_checkpoint": str(trainer.ckpt_path) if trainer.ckpt_path else None,
            "resumed_after_epoch": trainer.current_epoch,
        }
        (self.directory / "data_manifest.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        (self.directory / "requirements-freeze.txt").write_text(freeze, encoding="utf-8")
        self.start_time = time.monotonic()
        self.completed_epochs = trainer.current_epoch
        self._write_status("running", target_epochs=trainer.max_epochs)

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.epoch_time = time.monotonic()

    def on_train_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        # Lightning restores loop counters after on_fit_start.
        self.completed_epochs = trainer.current_epoch
        path = self.directory / "data_manifest.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata["resumed_after_epoch"] = trainer.current_epoch
        path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        self._write_status("running", target_epochs=trainer.max_epochs)

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        metrics = {
            key: float(value)
            for key, value in trainer.callback_metrics.items()
            if key
            in {
                "val/acc",
                "val/loss",
                "train/upper_loss_epoch",
                "train/lower_loss_epoch",
                "correction/corrected_accuracy",
            }
        }
        row = {
            "epoch": trainer.current_epoch + 1,
            "seconds": time.monotonic() - self.epoch_time,
            **metrics,
        }
        with (self.directory / "epoch_progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        print(f"LOCAL EBOMLC {json.dumps(row)}", flush=True)
        # Keep a recovery checkpoint even when monitored validation does not improve.
        # Write to a temporary file so a failed save preserves the previous checkpoint.
        temporary = self.directory / "latest.pending.ckpt"
        trainer.save_checkpoint(temporary)
        temporary.replace(self.directory / "latest.ckpt")
        self.completed_epochs = trainer.current_epoch + 1
        self._write_status("running", target_epochs=trainer.max_epochs)

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        callback = cast(ModelCheckpoint | None, trainer.checkpoint_callback)
        report = {
            "completed_epochs": trainer.current_epoch,
            "training_seconds": time.monotonic() - self.start_time,
            "best_checkpoint": callback.best_model_path if callback else None,
            "best_validation_accuracy": float(callback.best_model_score)
            if callback and callback.best_model_score is not None
            else None,
        }
        (self.directory / "training_summary.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        self._write_status("trained", target_epochs=trainer.max_epochs)

    def on_exception(
        self, trainer: Trainer, pl_module: LightningModule, exception: BaseException
    ) -> None:
        self._write_status("failed", error_type=type(exception).__name__, error=str(exception))

    def on_test_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.test_labels = []
        self.test_predictions = []
        self._write_status("evaluating")

    def on_test_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        inputs, labels = batch
        self.test_labels.append(labels.detach().cpu())
        self.test_predictions.append(pl_module(inputs).argmax(1).detach().cpu())

    def on_test_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        dm = cast(EBOMLCCIFAR10DataModule, cast(Any, trainer).datamodule)
        labels = torch.cat(self.test_labels).numpy()
        predicted = torch.cat(self.test_predictions).numpy()
        if len(labels) != len(cast(Any, dm.test_data)):
            raise ValueError("Clean-test report requires the complete official test split.")
        num_classes = int(getattr(dm, "num_classes", 10))
        confusion = np.bincount(
            labels * num_classes + predicted, minlength=num_classes * num_classes
        ).reshape(num_classes, num_classes)
        dataset_name = str(dm.metadata.get("dataset", "CIFAR-10")).upper()
        report = {
            "checkpoint": str(trainer.ckpt_path),
            "split": f"official {dataset_name} test, original labels",
            "samples": len(labels),
            "accuracy": float((predicted == labels).mean()),
            "loss": float(trainer.callback_metrics["test/loss"]),
            "class_names": dm.metadata.get("class_names", [str(i) for i in range(num_classes)]),
            "per_class_accuracy": (confusion.diagonal() / np.maximum(confusion.sum(1), 1)).tolist(),
            "confusion_counts": confusion.tolist(),
        }
        np.savez_compressed(
            self.directory / "test_predictions.npz",
            clean_labels=labels,
            predicted_labels=predicted,
            sample_index=np.arange(len(labels)),
        )
        (self.directory / "test_results.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        self._write_status(
            "complete", test_accuracy=report["accuracy"], test_samples=report["samples"]
        )
