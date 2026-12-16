"""Epoch-level label-correction diagnostics for synthetic noisy-label experiments."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from lightning import Callback, LightningModule, Trainer
from torch import Tensor


class EBOMLCLogger(Callback):
    """Log correction quality through any Lightning logger and save confusion matrices.

    This callback consumes diagnostic targets from EBOMLCLitModule outputs. They
    never enter optimizer objectives. Without clean targets, correction accuracy
    is unknowable: such batches are skipped rather than assigned fabricated scores.
    Counts are accumulated over the epoch, so variable-sized batches are weighted
    by their actual number of samples. Undefined ratios use zero.

    Args:
        num_classes: Number of classification labels.
        output_dir: Directory for per-epoch JSON reports; None selects
            ``trainer.log_dir / 'label_correction'``.
    """

    def __init__(self, num_classes: int, output_dir: str | Path | None = None) -> None:
        """Allocate counters and ground-truth-by-corrected-label confusion counts."""
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least two.")
        self.num_classes = num_classes
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.counts = torch.zeros(7, dtype=torch.long)
        self.confusion = torch.zeros((num_classes, num_classes), dtype=torch.long)
        self.last_metrics: dict[str, float] = {}

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Reset metrics on the current training device."""
        self.counts = self.counts.to(pl_module.device).zero_()
        self.confusion = self.confusion.to(pl_module.device).zero_()

    @torch.no_grad()
    def update(self, clean_labels: Tensor, noisy_labels: Tensor, corrected_labels: Tensor) -> None:
        """Accumulate true corruption, successful repairs, and harmful corrections."""
        tensors = (clean_labels, noisy_labels, corrected_labels)
        if any(tensor.ndim != 1 or tensor.shape != clean_labels.shape for tensor in tensors):
            raise ValueError("All label tensors must have the same one-dimensional shape.")
        if any(tensor.is_floating_point() or tensor.is_complex() for tensor in tensors):
            raise TypeError("Diagnostic labels must be integer class indices.")
        if any(bool(((tensor < 0) | (tensor >= self.num_classes)).any()) for tensor in tensors):
            raise ValueError("Diagnostic labels are outside the configured class range.")
        clean, noisy, corrected = [
            tensor.detach().to(self.counts.device).long() for tensor in tensors
        ]
        corrupted = noisy != clean
        changed = corrected != noisy
        correct = corrected == clean
        counts = torch.stack(
            [
                clean.new_tensor(clean.numel()),
                corrupted.sum(),
                changed.sum(),
                (corrupted & correct).sum(),
                correct.sum(),
                (~corrupted & correct).sum(),
                (~corrupted & changed).sum(),
            ]
        )
        self.counts.add_(counts)
        self.confusion.add_(
            torch.bincount(
                clean * self.num_classes + corrected, minlength=self.num_classes**2
            ).reshape(self.num_classes, self.num_classes)
        )

    def compute(self) -> dict[str, float]:
        """Compute micro-averaged quality metrics from whole-epoch counts."""
        total, corrupted, changed, repaired, correct, retained, damaged = self.counts.tolist()
        clean_count = total - corrupted
        return {
            "samples": float(total),
            "corrupted_samples": float(corrupted),
            "changed_samples": float(changed),
            "repaired_samples": float(repaired),
            "noise_rate": corrupted / max(total, 1),
            "noisy_accuracy": clean_count / max(total, 1),
            "corrected_accuracy": correct / max(total, 1),
            "accuracy_gain": (correct - clean_count) / max(total, 1),
            "correction_precision": repaired / max(changed, 1),
            "correction_recall": repaired / max(corrupted, 1),
            "change_rate": changed / max(total, 1),
            "clean_retention": retained / max(clean_count, 1),
            "false_correction_rate": damaged / max(clean_count, 1),
        }

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Read detached diagnostic predictions returned by the training module."""
        if not isinstance(outputs, Mapping) or "clean_labels" not in outputs:
            return
        self.update(outputs["clean_labels"], outputs["noisy_labels"], outputs["corrected_labels"])

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Log reduced metrics and persist an interpretable confusion report on rank zero."""
        self.counts = trainer.strategy.reduce(self.counts, reduce_op="sum")
        self.confusion = trainer.strategy.reduce(self.confusion, reduce_op="sum")
        if self.counts[0].item() == 0:
            return
        self.last_metrics = self.compute()
        pl_module.log_dict(
            {f"correction/{key}": value for key, value in self.last_metrics.items()},
            on_step=False,
            on_epoch=True,
            sync_dist=False,
        )
        if trainer.is_global_zero:
            directory = (
                self.output_dir
                or Path(trainer.log_dir or trainer.default_root_dir) / "label_correction"
            )
            directory.mkdir(parents=True, exist_ok=True)
            confusion = self.confusion.cpu()
            normalized = confusion.double() / confusion.sum(dim=1, keepdim=True).clamp_min(1)
            report = {
                "epoch": trainer.current_epoch,
                "metrics": self.last_metrics,
                "confusion_axes": {"rows": "clean_label", "columns": "corrected_label"},
                "confusion_counts": confusion.tolist(),
                "confusion_row_probabilities": normalized.tolist(),
            }
            path = directory / f"epoch_{trainer.current_epoch:04d}.json"
            path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
