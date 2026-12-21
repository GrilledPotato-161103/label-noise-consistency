"""Train a ResNet-18 backbone on CIFAR-10 with dense-early + per-epoch checkpoint caching.

Usage (native 32x32 CIFAR-stem ResNet-18, ~3-5 min on RTX 4060):
    conda run --no-capture-output --prefix ./venv python scripts/train_cifar10_backbone.py \
        --data-dir data --output-dir outputs/cifar10_resnet18_seed42 \
        --epochs 100 --batch-size 128 --seed 42

Select 1/2^n dyadic checkpoints strictly on held-out CIFAR-10 val + compute CIFAR-100 RMS=1:
    conda run --no-capture-output --prefix ./venv python scripts/select_stride_checkpoints.py \
        --run-dir outputs/cifar10_resnet18_seed42 --rms-dataset cifar100 --prune-unselected
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rootutils
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10
from torchvision.models import resnet18

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.components.checkpoint_frozen_resnet import (
    DATASET_STATS,
    apply_cifar_resnet_stem,
)

CIFAR10_MEAN, CIFAR10_STD = DATASET_STATS["cifar10"]
IMAGENET_MEAN, IMAGENET_STD = DATASET_STATS["imagenet"]


def seed_all(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _stratified_split(
    targets: list[int], val_fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    """Create disjoint class-stratified train/val indices from the official 50k train split."""
    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(targets):
        by_class[int(label)].append(idx)

    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    for label in sorted(by_class):
        pool = np.array(by_class[label], dtype=np.int64)
        rng.shuffle(pool)
        n_val = max(1, round(len(pool) * val_fraction))
        val_idx.extend(pool[:n_val].tolist())
        train_idx.extend(pool[n_val:].tolist())
    return train_idx, val_idx


def build_transforms(stem: str) -> tuple[transforms.Compose, transforms.Compose]:
    """Build standard CIFAR-10 transforms matching the chosen ResNet-18 stem."""
    if stem == "cifar":
        train_tf = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
            ]
        )
        val_tf = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
            ]
        )
        return train_tf, val_tf

    train_tf = transforms.Compose(
        [
            transforms.Resize(224, antialias=True),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize(224, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, val_tf


@torch.inference_mode()
def evaluate_model(
    model: nn.Module, loader: DataLoader[Any], device: torch.device
) -> tuple[float, float]:
    """Evaluate top-1 accuracy and mean cross-entropy loss."""
    was_training = model.training
    model.eval()
    total_correct = 0
    total_loss = 0.0
    total_samples = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        total_loss += float(F.cross_entropy(logits, targets, reduction="sum").item())
        total_correct += int((logits.argmax(dim=1) == targets).sum().item())
        total_samples += int(targets.numel())
    if was_training:
        model.train()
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
    stem: str,
) -> dict[str, Any]:
    """Persist an FP32 backbone-only snapshot and append its CIFAR-10 val metrics to JSONL."""
    ckpt_path = candidates_dir / f"{tag}.pt"
    backbone_state = extract_fp32_backbone_state(model)
    record = {
        "tag": tag,
        "checkpoint_path": str(ckpt_path.resolve()),
        "relative_path": f"candidates/{tag}.pt",
        "step": int(step),
        "epoch": int(epoch),
        "val_acc": float(val_acc),
        "val_loss": float(val_loss),
        "lr": float(lr),
        "seed": int(seed),
        "stem": stem,
    }
    torch.save({"backbone_state_dict": backbone_state, "metadata": record}, ckpt_path)
    with trace_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a ResNet-18 backbone on CIFAR-10 with dense-early + per-epoch caching."
    )
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--stem",
        type=str,
        default="cifar",
        choices=("cifar", "imagenet"),
        help="'cifar' (default) uses native 32x32 3x3 stride-1 stem; 'imagenet' resizes to 224x224.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--dense-early-epochs",
        type=int,
        default=5,
        help="Initial epochs with sub-epoch val evaluation & checkpointing to capture coarse 1/2^n steps.",
    )
    parser.add_argument("--dense-step-interval", type=int, default=25)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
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

    train_tf, val_tf = build_transforms(args.stem)
    train_view = CIFAR10(root=args.data_dir, train=True, download=True, transform=train_tf)
    val_view = CIFAR10(root=args.data_dir, train=True, download=False, transform=val_tf)
    test_ds = CIFAR10(root=args.data_dir, train=False, download=True, transform=val_tf)

    train_idx, val_idx = _stratified_split(
        list(train_view.targets), val_fraction=args.val_fraction, seed=args.split_seed
    )
    train_ds = Subset(train_view, train_idx)
    val_ds = Subset(val_view, val_idx)

    loader_kwargs: dict[str, Any] = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, drop_last=False, **loader_kwargs)

    model = resnet18(weights=None, num_classes=10)
    if args.stem == "cifar":
        apply_cifar_resnet_stem(model)
    model = model.to(device)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    run_metadata = {
        "dataset": "cifar10",
        "backbone_dataset": "cifar10" if args.stem == "cifar" else "imagenet",
        "architecture": "torchvision.models.resnet18",
        "stem": args.stem,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "dense_early_epochs": args.dense_early_epochs,
        "dense_step_interval": args.dense_step_interval,
        "amp": use_amp,
        "device": str(device),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2), encoding="utf-8"
    )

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
        stem=args.stem,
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
                    stem=args.stem,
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
            stem=args.stem,
        )
        elapsed = time.time() - start_time
        print(
            f"[ep={epoch:03d}/{args.epochs:03d} step={global_step}] "
            f"val_acc={val_acc:.4f} best={best_val_acc:.4f} val_loss={val_loss:.4f} "
            f"elapsed={elapsed / 60:.1f}m",
            flush=True,
        )

    final_test_acc, final_test_loss = evaluate_model(model, test_loader, device)
    run_metadata["final_cifar10_test_acc"] = final_test_acc
    run_metadata["final_cifar10_test_loss"] = final_test_loss
    run_metadata["best_cifar10_val_acc"] = best_val_acc
    (output_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2), encoding="utf-8"
    )
    print(
        f"[DONE] best_val_acc={best_val_acc:.4f} final_test_acc={final_test_acc:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
