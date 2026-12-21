"""Select dyadic 1/2^n performance-step checkpoints strictly on backbone validation accuracy.

Works seamlessly for both `train_cifar10_backbone.py` (records with `val_acc`) and
`train_imagenet10_backbone.py` (records with `imagenet10_val_acc`).

Formula:
    A_target(n) = A_max - (A_max - A_0) / 2^n
Default exponents: n in {0, 0.5, 1, 2, 3, 4, 5, inf}
- n = 0   -> step=0 random initialization E_0
- n = 0.5 -> ~29.3% progress from A_0 toward A_max (captures the ~0.3 entry regime)
- n = 1..5 -> 50%, 75%, 87.5%, 93.75%, 96.875% progress (densely resolving late collapse)
- n = inf -> peak backbone validation checkpoint A_max

Optionally computes each selected checkpoint's downstream train-split Global Per-Coordinate
RMS = 1 scale (`--rms-dataset cifar100` or `cifar10`) and writes `CheckpointManifest.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import rootutils
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR10, CIFAR100

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.datamodule.cifar10 import normalize_cifar10_images
from src.data.datamodule.ebomlc_cifar100 import normalize_cifar100_images
from src.models.components.checkpoint_frozen_resnet import (
    CheckpointFrozenResNet18Classifier,
    StemMode,
    compute_per_coordinate_rms,
)

DEFAULT_EXPONENTS: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, math.inf)
RmsDataset = Literal["none", "cifar10", "cifar100"]


def _record_val_acc(item: dict[str, Any]) -> float:
    if "val_acc" in item:
        return float(item["val_acc"])
    if "imagenet10_val_acc" in item:
        return float(item["imagenet10_val_acc"])
    raise KeyError("Candidate record must contain 'val_acc' or 'imagenet10_val_acc'.")


def _record_val_loss(item: dict[str, Any]) -> float:
    if "val_loss" in item:
        return float(item["val_loss"])
    if "imagenet10_val_loss" in item:
        return float(item["imagenet10_val_loss"])
    return float("nan")


def parse_exponents(raw: str | Sequence[str]) -> list[float]:
    """Parse comma- or space-separated dyadic exponents such as '0,0.5,1,2,3,4,5,inf'."""
    parts = [raw] if isinstance(raw, str) else list(raw)
    values: list[float] = []
    for part in parts:
        for token in part.split(","):
            cleaned = token.strip().lower()
            if not cleaned:
                continue
            val = math.inf if cleaned in ("inf", "best") else float(cleaned)
            if val < 0:
                raise ValueError(f"Stride exponent must be nonnegative, got {val!r}.")
            values.append(val)
    if not values:
        raise ValueError("At least one stride exponent must be provided.")
    return values


def dyadic_target_accuracy(a0: float, a_max: float, exponent: float) -> float:
    """Compute A_target(n) = A_max - (A_max - A_0) / 2^n."""
    if math.isinf(exponent):
        return float(a_max)
    return float(a_max - (a_max - a0) / (2.0**exponent))


def select_dyadic_stride_checkpoints(
    records: Sequence[dict[str, Any]],
    exponents: Sequence[float] = DEFAULT_EXPONENTS,
    *,
    baseline_acc: float | None = 0.10,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically select the first checkpoint crossing each dyadic target A_target(n)."""
    if not records:
        raise ValueError("Candidate checkpoint trace is empty.")

    ordered = sorted(records, key=lambda item: (int(item["step"]), int(item["epoch"])))
    best_record = max(ordered, key=lambda item: (_record_val_acc(item), -int(item["step"])))
    a_max = _record_val_acc(best_record)
    a0 = _record_val_acc(ordered[0]) if baseline_acc is None else float(baseline_acc)
    if a_max < a0:
        raise ValueError(f"Peak val accuracy {a_max:.4f} is below baseline {a0:.4f}.")

    seen_tags: dict[str, str] = {}
    selected: list[dict[str, Any]] = []

    for exp in exponents:
        label = "inf" if math.isinf(exp) else f"{exp:g}"
        stride_id = f"n_{label.replace('.', 'p')}"
        target = dyadic_target_accuracy(a0, a_max, exp)

        if exp == 0.0:
            chosen = ordered[0]
        elif math.isinf(exp):
            chosen = best_record
        else:
            crossing = [item for item in ordered if _record_val_acc(item) >= target]
            chosen = crossing[0] if crossing else best_record

        chosen_tag = str(chosen["tag"])
        duplicate_of = seen_tags.get(chosen_tag)
        if duplicate_of is None:
            seen_tags[chosen_tag] = stride_id

        selected.append(
            {
                "checkpoint_id": stride_id,
                "stride_n": None if math.isinf(exp) else float(exp),
                "stride_label": label,
                "progress_fraction": 1.0 if math.isinf(exp) else float(1.0 - 2.0 ** (-exp)),
                "target_val_acc": target,
                "actual_val_acc": _record_val_acc(chosen),
                "actual_val_loss": _record_val_loss(chosen),
                "step": int(chosen["step"]),
                "epoch": int(chosen["epoch"]),
                "source_tag": chosen_tag,
                "source_checkpoint_path": str(chosen["checkpoint_path"]),
                "duplicate_of": duplicate_of,
            }
        )

    summary = {
        "baseline_acc_a0": a0,
        "peak_val_acc_a_max": a_max,
        "peak_step": int(best_record["step"]),
        "peak_epoch": int(best_record["epoch"]),
        "total_candidates": len(ordered),
        "selected_levels": len(selected),
        "unique_checkpoints": len(seen_tags),
    }
    return selected, summary


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.inference_mode()
def compute_downstream_train_rms_scale(
    checkpoint_path: Path,
    train_images: torch.Tensor,
    *,
    stem: StemMode,
    input_dataset: str,
    backbone_dataset: str,
    num_classes: int,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[float, float, str]:
    """Compute downstream train-split Global Per-Coordinate RMS scale (`feature_scale = 1 / rms`)."""
    raw_model = CheckpointFrozenResNet18Classifier(
        num_classes=num_classes,
        checkpoint_path=str(checkpoint_path),
        stem=stem,
        input_dataset=input_dataset,
        backbone_dataset=backbone_dataset,
        strict_fp32=True,
        feature_scale=1.0,
    ).to(device)
    raw_model.eval()
    chunks: list[torch.Tensor] = []
    loader = DataLoader(TensorDataset(train_images), batch_size=batch_size, shuffle=False)
    for (batch_images,) in loader:
        chunks.append(raw_model.extract_features(batch_images.to(device)).cpu())
    all_features = torch.cat(chunks, dim=0)
    rms = compute_per_coordinate_rms(all_features)
    feature_scale = 1.0 / rms
    scaled_model = CheckpointFrozenResNet18Classifier(
        num_classes=num_classes,
        checkpoint_path=str(checkpoint_path),
        stem=stem,
        input_dataset=input_dataset,
        backbone_dataset=backbone_dataset,
        strict_fp32=True,
        feature_scale=feature_scale,
    )
    return rms, feature_scale, scaled_model.feature_signature()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select dyadic 1/2^n checkpoints strictly on backbone validation accuracy."
    )
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument(
        "--exponents",
        nargs="+",
        default=["0,0.5,1,2,3,4,5,inf"],
        help="Comma- or space-separated dyadic stride exponents n for A_max - (A_max - A_0)/2^n.",
    )
    parser.add_argument(
        "--baseline-acc",
        type=str,
        default="0.10",
        help="Chance baseline A_0 (float, or 'step0' to use measured E_0 val accuracy).",
    )
    parser.add_argument(
        "--rms-dataset",
        type=str,
        default="none",
        choices=("none", "cifar10", "cifar100"),
        help="Downstream training set for Global Per-Coordinate RMS = 1 scale computation.",
    )
    parser.add_argument(
        "--compute-cifar10-rms",
        action="store_true",
        help="Backward-compatible alias for --rms-dataset cifar10.",
    )
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument(
        "--prune-unselected",
        action="store_true",
        help="Delete unselected candidate `.pt` files after exporting the selected checkpoints.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    trace_path = run_dir / "candidate_checkpoints.jsonl"
    if not trace_path.is_file():
        raise FileNotFoundError(f"Candidate trace not found: {trace_path}")

    run_meta_path = run_dir / "run_metadata.json"
    run_meta = json.loads(run_meta_path.read_text(encoding="utf-8")) if run_meta_path.is_file() else {}
    stem = cast(StemMode, run_meta.get("stem", "imagenet"))
    backbone_dataset = str(
        run_meta.get("backbone_dataset", "cifar10" if stem == "cifar" else "imagenet")
    )

    records = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    exponents = parse_exponents(args.exponents)
    baseline = None if args.baseline_acc.strip().lower() == "step0" else float(args.baseline_acc)
    selected, summary = select_dyadic_stride_checkpoints(
        records, exponents, baseline_acc=baseline
    )

    out_dir = Path(args.output_dir) if args.output_dir else run_dir / "selected"
    out_dir.mkdir(parents=True, exist_ok=True)

    rms_dataset: RmsDataset = (
        "cifar10" if args.compute_cifar10_rms else cast(RmsDataset, args.rms_dataset)
    )
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    train_images: torch.Tensor | None = None
    downstream_classes = 100 if rms_dataset == "cifar100" else 10
    input_dataset = "cifar100" if rms_dataset == "cifar100" else "cifar10"

    if rms_dataset == "cifar10":
        raw_ds = CIFAR10(root=args.data_dir, train=True, download=True)
        train_images = normalize_cifar10_images(raw_ds.data)
    elif rms_dataset == "cifar100":
        raw_ds100 = CIFAR100(root=args.data_dir, train=True, download=True)
        train_images = normalize_cifar100_images(raw_ds100.data)

    exported_paths: dict[str, Path] = {}
    kept_sources: set[Path] = set()
    rms_cache: dict[str, tuple[float, float, str]] = {}

    for entry in selected:
        src_path = Path(entry["source_checkpoint_path"])
        kept_sources.add(src_path.resolve())
        source_tag = entry["source_tag"]
        if source_tag not in exported_paths:
            dst_path = out_dir / f"{entry['checkpoint_id']}_{source_tag}.pt"
            shutil.copy2(src_path, dst_path)
            exported_paths[source_tag] = dst_path

        dst_path = exported_paths[source_tag]
        entry["exported_checkpoint_path"] = str(dst_path.resolve())
        entry["weights_sha256"] = file_sha256(dst_path)
        entry["stem"] = stem
        entry["backbone_dataset"] = backbone_dataset

        if train_images is not None:
            if source_tag not in rms_cache:
                rms_cache[source_tag] = compute_downstream_train_rms_scale(
                    dst_path,
                    train_images,
                    stem=stem,
                    input_dataset=input_dataset,
                    backbone_dataset=backbone_dataset,
                    num_classes=downstream_classes,
                    device=device,
                    batch_size=args.batch_size,
                )
            rms, feature_scale, signature = rms_cache[source_tag]
            entry["downstream_rms_dataset"] = rms_dataset
            entry["downstream_train_rms"] = rms
            entry["feature_scale"] = feature_scale
            entry["feature_signature"] = signature
        else:
            model = CheckpointFrozenResNet18Classifier(
                num_classes=downstream_classes,
                checkpoint_path=str(dst_path),
                stem=stem,
                input_dataset=input_dataset,
                backbone_dataset=backbone_dataset,
                strict_fp32=True,
                feature_scale=1.0,
            )
            entry["downstream_rms_dataset"] = None
            entry["downstream_train_rms"] = None
            entry["feature_scale"] = 1.0
            entry["feature_signature"] = model.feature_signature()

    if args.prune_unselected:
        candidates_dir = run_dir / "candidates"
        if candidates_dir.is_dir():
            for ckpt in candidates_dir.glob("*.pt"):
                if ckpt.resolve() not in kept_sources:
                    ckpt.unlink()

    manifest = {
        "schema_version": 2,
        "run_dir": str(run_dir.resolve()),
        "backbone_source_dataset": run_meta.get("dataset", "unknown"),
        "stem": stem,
        "backbone_dataset": backbone_dataset,
        "selection_rule": "A_target(n) = A_max - (A_max - A_0) / 2^n (backbone val only)",
        "summary": summary,
        "checkpoints": selected,
    }
    manifest_path = out_dir / "CheckpointManifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote manifest ({summary['unique_checkpoints']} unique checkpoints): {manifest_path}")


if __name__ == "__main__":
    main()
