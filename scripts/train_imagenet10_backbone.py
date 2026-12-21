"""Train a ResNet-18 backbone on Original ImageNet-10 with dense-early + per-epoch caching.

Usage:
    conda run --no-capture-output --prefix ./venv python scripts/train_imagenet10_backbone.py \
        --data-dir data/imagenet10 \
        --output-dir outputs/imagenet10_backbone_seed42 \
        --epochs 100 --batch-size 64 --seed 42

Why dense-early + per-epoch saving?
    On 10-class ImageNet-10, ResNet-18 jumps rapidly past 50% validation accuracy during
    epochs 1-5. Saving step=0 (random init), sub-epoch snapshots during epochs 1-5, and
    every epoch thereafter ensures `scripts/select_stride_checkpoints.py` can select exact
    dyadic 1/2^n performance-step checkpoints strictly on ImageNet-10 val accuracy once
    peak accuracy `A_max` is known, without guessing `A_max` upfront.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import rootutils
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from torchvision.models import resnet18

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.components.imagenet10 import (
    ORIGINAL_IMAGENET10_CLASSES,
    load_imagenet10_datasets,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_all(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Standard 224x224 ImageNet train and validation transforms."""
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, val_tf


@torch.inference_mode()
def evaluate_model(
    model: nn.Module, loader: DataLoader[Any], device: torch.device
) -> tuple[float, float]:
    """Evaluate top-1 accuracy and mean cross-entropy loss on ImageNet-10 validation."""
    was_training = model.training
    model.eval()
    total_correct = 0
    total_loss = 0.0
    total_samples = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss = F.cross_entropy(logits, targets, reduction="sum")
        total_loss += float(loss.item())
        total_correct += int((logits.argmax(dim=1) == targets).sum().item())
        total_samples += int(targets.numel())
    if was_training:
        model.train()
    if total_samples == 0:
        raise ValueError("Validation dataloader is empty.")
    return total_correct / total_samples, total_loss / total_samples


def extract_fp32_backbone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Export all non-fc ResNet-18 parameters and buffers in clean CPU FP32."""
    state: dict[str, torch.Tensor] = {}
    for key, tensor in model.state_dict().items():
        if key.startswith("fc."):
            continue
        cpu_tensor = tensor.detach().cpu()
        state[key] = cpu_tensor.float() if cpu_tensor.is_floating_point() else cpu_tensor.clone()
    return state


def save_candidate_checkpoint(
    model: nn.Module,
    candidates_dir: Path,
    trace_path: Path,
    *,
    tag: str,
    step: int,
    epoch: int,
    val_acc: float,
    val_loss: float,
    lr: float,
    seed: int,
) -> dict[str, Any]:
    """Persist an FP32 backbone-only snapshot and append its validation record to JSONL."""
    ckpt_path = candidates_dir / f"{tag}.pt"
    backbone_state = extract_fp32_backbone_state(model)
    record = {
        "tag": tag,
        "checkpoint_path": str(ckpt_path.resolve()),
        "relative_path": f"candidates/{tag}.pt",
        "step": int(step),
        "epoch": int(epoch),
        "imagenet10_val_acc": float(val_acc),
        "imagenet10_val_loss": float(val_loss),
        "lr": float(lr),
        "seed": int(seed),
    }
    torch.save({"backbone_state_dict": backbone_state, "metadata": record}, ckpt_path)
    with trace_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a ResNet-18 backbone on Original ImageNet-10 with dense-early caching."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/imagenet10",
        help="Path to Original ImageNet-10 (train/val or single 10-synset folder, or full ILSVRC root).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to write candidate checkpoints and candidate_checkpoints.jsonl.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-per-class", type=int, default=50)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--dense-early-epochs",
        type=int,
        default=5,
        help="Number of initial epochs during which sub-epoch snapshots are evaluated and saved.",
    )
    parser.add_argument(
        "--dense-step-interval",
        type=int,
        default=15,
        help="Optimizer step interval for dense early snapshots.",
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use CUDA AMP during ImageNet-10 pretraining (exported checkpoints are always FP32).",
    )
    parser.add_argument(
        "--strict-synsets",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce the exact 10 canonical Chang et al. (2017) synset folder names.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "cpu"),
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run a tiny synthetic 10-class smoke test without ImageNet-10 files on disk.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_all(args.seed)

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    use_amp = bool(args.amp and device.type == "cuda")

    output_dir = Path(args.output_dir)
    candidates_dir = output_dir / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / "candidate_checkpoints.jsonl"
    if trace_path.exists():
        trace_path.unlink()

    if args.synthetic_smoke:
        g = torch.Generator().manual_seed(args.seed)
        train_ds: Any = TensorDataset(
            torch.randn(160, 3, 224, 224, generator=g),
            torch.arange(160) % 10,
        )
        val_ds: Any = TensorDataset(
            torch.randn(50, 3, 224, 224, generator=g),
            torch.arange(50) % 10,
        )
        dataset_meta: dict[str, Any] = {
            "layout": "synthetic_smoke",
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
        }
    else:
        train_tf, val_tf = build_transforms()
        train_ds, val_ds, dataset_meta = load_imagenet10_datasets(
            args.data_dir,
            train_tf,
            val_tf,
            val_per_class=args.val_per_class,
            split_seed=args.split_seed,
            strict_synsets=args.strict_synsets,
        )

    loader_kwargs: dict[str, Any] = {
        "batch_size": args.batch_size,
        "num_workers": 0 if args.synthetic_smoke else args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **loader_kwargs)

    model = resnet18(weights=None, num_classes=10).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    run_metadata = {
        "dataset": "original_imagenet10",
        "classes": [spec.__dict__ for spec in ORIGINAL_IMAGENET10_CLASSES],
        "dataset_meta": dataset_meta,
        "architecture": "torchvision.models.resnet18",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "dense_early_epochs": args.dense_early_epochs,
        "dense_step_interval": args.dense_step_interval,
        "amp": use_amp,
        "device": str(device),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2), encoding="utf-8"
    )

    # Save step=0 random initialization E_0 before any gradient update.
    start_time = time.time()
    val_acc, val_loss = evaluate_model(model, val_loader, device)
    save_candidate_checkpoint(
        model,
        candidates_dir,
        trace_path,
        tag="step000000_ep000",
        step=0,
        epoch=0,
        val_acc=val_acc,
        val_loss=val_loss,
        lr=args.lr,
        seed=args.seed,
    )
    print(f"[step=0 ep=0] val_acc={val_acc:.4f} val_loss={val_loss:.4f}", flush=True)

    global_step = 0
    best_val_acc = val_acc
    for epoch in range(1, args.epochs + 1):
        model.train()
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = F.cross_entropy(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            global_step += 1

            if (
                epoch <= args.dense_early_epochs
                and args.dense_step_interval > 0
                and global_step % args.dense_step_interval == 0
            ):
                val_acc, val_loss = evaluate_model(model, val_loader, device)
                best_val_acc = max(best_val_acc, val_acc)
                save_candidate_checkpoint(
                    model,
                    candidates_dir,
                    trace_path,
                    tag=f"step{global_step:06d}_ep{epoch:03d}",
                    step=global_step,
                    epoch=epoch,
                    val_acc=val_acc,
                    val_loss=val_loss,
                    lr=float(optimizer.param_groups[0]["lr"]),
                    seed=args.seed,
                )

        scheduler.step()
        val_acc, val_loss = evaluate_model(model, val_loader, device)
        best_val_acc = max(best_val_acc, val_acc)
        save_candidate_checkpoint(
            model,
            candidates_dir,
            trace_path,
            tag=f"ep{epoch:03d}_step{global_step:06d}",
            step=global_step,
            epoch=epoch,
            val_acc=val_acc,
            val_loss=val_loss,
            lr=float(optimizer.param_groups[0]["lr"]),
            seed=args.seed,
        )
        elapsed = time.time() - start_time
        print(
            f"[ep={epoch:03d}/{args.epochs:03d} step={global_step}] "
            f"val_acc={val_acc:.4f} best={best_val_acc:.4f} val_loss={val_loss:.4f} "
            f"elapsed={elapsed / 60:.1f}m",
            flush=True,
        )


if __name__ == "__main__":
    main()
