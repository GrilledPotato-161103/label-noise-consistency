"""Resumable standalone runner for the CIFAR-10 -> 1/2^n stride -> CIFAR-100 EBOMLC pipeline.

Designed to run completely detached from any chat/terminal session (e.g. via Windows
`Start-Process`), writing live atomic JSON status to `<output-root>/pipeline_status.json`
and streaming full logs to `<output-root>/pipeline.log`.

Stages executed automatically (resumable: completed stages/checkpoints are skipped):
1. Select 1/2^n dyadic checkpoints from `<backbone-run-dir>` + compute CIFAR-100 RMS=1 scales.
2. Run untouched `src/train.py experiment=ebomlc_cifar10_to_cifar100` for every unique
   selected checkpoint in `CheckpointManifest.json`.
3. Run `scripts/evaluate_stride_transfer.py` for concept decomposition, baselines, and
   post-hoc classifier (w) / corrector (a) diagnostics.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def write_status(status_path: Path, payload: dict[str, Any]) -> None:
    """Atomically write pipeline status JSON so inspect scripts never see partial reads."""
    status_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = status_path.with_suffix(".pending.json")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(status_path)


def run_step(cmd: list[str], cwd: Path, log_path: Path) -> None:
    """Run a subprocess, appending combined stdout/stderr directly to `log_path`."""
    header = f"\n=== [{_now_iso()}] RUN: {' '.join(cmd)} ===\n"
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(header)
        log_file.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        ret = proc.wait()
        log_file.write(f"=== [{_now_iso()}] EXIT CODE: {ret} ===\n")
        log_file.flush()
    if ret != 0:
        raise RuntimeError(f"Command failed with exit code {ret}: {' '.join(cmd)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detached resumable runner: 1/2^n checkpoint selection -> CIFAR-100 EBOMLC -> analysis."
    )
    parser.add_argument(
        "--backbone-run-dir",
        type=str,
        default="outputs/cifar10_resnet18_seed42",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="outputs/cifar10_to_cifar100_stride_seed42",
    )
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--noise-type", type=str, default="symmetric", choices=("symmetric", "superclass"))
    parser.add_argument("--flip-percent", type=float, default=40.0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--backbone-epochs", type=int, default=100)
    parser.add_argument("--backbone-batch-size", type=int, default=128)
    parser.add_argument("--backbone-lr", type=float, default=0.1)
    parser.add_argument("--backbone-num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--accelerator", type=str, default="gpu")
    parser.add_argument("--prune-unselected", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wandb", action="store_true", help="Log every EBOMLC run and final summary to W&B.")
    parser.add_argument("--wandb-project", type=str, default="label-noise-consistency")
    parser.add_argument("--wandb-group", type=str, default=None)
    parser.add_argument("--wandb-entity", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    python_exe = sys.executable
    backbone_dir = (repo_root / args.backbone_run_dir).resolve()
    output_root = (repo_root / args.output_root).resolve()
    ebomlc_runs_dir = output_root / "ebomlc_runs"
    manifest_path = backbone_dir / "selected" / "CheckpointManifest.json"
    analysis_json = output_root / "stride_transfer_analysis.json"
    status_path = output_root / "pipeline_status.json"
    log_path = output_root / "pipeline.log"

    output_root.mkdir(parents=True, exist_ok=True)
    ebomlc_runs_dir.mkdir(parents=True, exist_ok=True)
    started_monotonic = time.monotonic()

    status: dict[str, Any] = {
        "status": "running",
        "stage": "init",
        "pid": os.getpid(),
        "python_executable": python_exe,
        "started_at": _now_iso(),
        "updated_at": _now_iso(),
        "elapsed_seconds": 0.0,
        "backbone_run_dir": str(backbone_dir),
        "manifest_path": str(manifest_path),
        "ebomlc_runs_dir": str(ebomlc_runs_dir),
        "analysis_json": str(analysis_json),
        "log_path": str(log_path),
        "config": {
            "noise_type": args.noise_type,
            "flip_percent": args.flip_percent,
            "epochs": args.epochs,
            "seed": args.seed,
            "accelerator": args.accelerator,
        },
        "current_checkpoint": None,
        "completed_checkpoints": [],
        "total_checkpoints": 0,
        "error": None,
    }

    def update(stage: str, **extra: Any) -> None:
        status["stage"] = stage
        status["updated_at"] = _now_iso()
        status["elapsed_seconds"] = round(time.monotonic() - started_monotonic, 1)
        status.update(extra)
        write_status(status_path, status)

    try:
        # Stage 0: Train CIFAR-10 ResNet-18 backbone if candidate checkpoints are not yet on disk.
        trace_path = backbone_dir / "candidate_checkpoints.jsonl"
        if not manifest_path.is_file() and not trace_path.is_file():
            update("train_cifar10_backbone")
            bb_cmd = [
                python_exe,
                "scripts/train_cifar10_backbone.py",
                "--data-dir",
                args.data_dir,
                "--output-dir",
                str(backbone_dir),
                "--stem",
                "cifar",
                "--epochs",
                str(args.backbone_epochs),
                "--batch-size",
                str(args.backbone_batch_size),
                "--lr",
                str(args.backbone_lr),
                "--seed",
                str(args.seed),
                "--num-workers",
                str(args.backbone_num_workers),
                "--device",
                "cuda" if args.accelerator == "gpu" else args.accelerator,
            ]
            run_step(bb_cmd, repo_root, log_path)

        # Stage 1: Select 1/2^n checkpoints & compute CIFAR-100 Global Per-Coordinate RMS = 1 scales.
        if not manifest_path.is_file():
            update("select_stride_checkpoints")
            cmd = [
                python_exe,
                "scripts/select_stride_checkpoints.py",
                "--run-dir",
                str(backbone_dir),
                "--rms-dataset",
                "cifar100",
                "--data-dir",
                args.data_dir,
            ]
            if args.prune_unselected:
                cmd.append("--prune-unselected")
            run_step(cmd, repo_root, log_path)

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        unique_entries = [e for e in manifest["checkpoints"] if e.get("duplicate_of") is None]
        status["total_checkpoints"] = len(unique_entries)

        # Stage 2: Run untouched EBOMLC on CIFAR-100 for every unique 1/2^n checkpoint.
        for entry in unique_entries:
            ckpt_id = str(entry["checkpoint_id"])
            run_dir = ebomlc_runs_dir / ckpt_id
            if (run_dir / "test_results.json").is_file():
                if ckpt_id not in status["completed_checkpoints"]:
                    status["completed_checkpoints"].append(ckpt_id)
                continue

            update("ebomlc_training", current_checkpoint=ckpt_id)
            ckpt_file = str(entry["exported_checkpoint_path"]).replace("\\", "/")
            run_dir_arg = str(run_dir).replace("\\", "/")
            scale = float(entry.get("feature_scale", 1.0))

            experiment_cfg = (
                "ebomlc_cifar10_to_cifar100_wandb" if args.wandb else "ebomlc_cifar10_to_cifar100"
            )
            wandb_group = (
                args.wandb_group
                or f"c10-to-c100-{args.noise_type}{int(args.flip_percent)}-seed{args.seed}"
            )
            cmd = [
                python_exe,
                "src/train.py",
                f"experiment={experiment_cfg}",
                f"model.net.checkpoint_path={ckpt_file}",
                f"model.net.feature_scale={scale}",
                f"data.noise_type={args.noise_type}",
                f"data.flip_percent={args.flip_percent}",
                f"trainer.accelerator={args.accelerator}",
                f"trainer.min_epochs={args.epochs}",
                f"trainer.max_epochs={args.epochs}",
                f"seed={args.seed}",
                f"hydra.run.dir={run_dir_arg}",
            ]
            if args.wandb:
                run_name = f"c10-to-c100-{ckpt_id}-{args.noise_type}{int(args.flip_percent)}-s{args.seed}"
                cmd.extend(
                    [
                        f"logger.wandb.project={args.wandb_project}",
                        f"logger.wandb.group={wandb_group}",
                        f"logger.wandb.name={run_name}",
                    ]
                )
                if args.wandb_entity:
                    cmd.append(f"logger.wandb.entity={args.wandb_entity}")
            run_step(cmd, repo_root, log_path)
            status["completed_checkpoints"].append(ckpt_id)
            update("ebomlc_training", current_checkpoint=None)

        # Stage 3: Intrinsic concept decomposition, linear baselines, and post-hoc w/a diagnostics.
        update("evaluate_concept_states", current_checkpoint=None)
        eval_cmd = [
            python_exe,
            "scripts/evaluate_stride_transfer.py",
            "--manifest",
            str(manifest_path),
            "--ebomlc-runs-dir",
            str(ebomlc_runs_dir),
            "--output-json",
            str(analysis_json),
            "--data-dir",
            args.data_dir,
            "--noise-type",
            args.noise_type,
            "--flip-percent",
            str(args.flip_percent),
            "--seed",
            str(args.seed),
        ]
        if args.wandb:
            wandb_group = (
                args.wandb_group
                or f"c10-to-c100-{args.noise_type}{int(args.flip_percent)}-seed{args.seed}"
            )
            eval_cmd.extend(
                [
                    "--wandb",
                    "--wandb-project",
                    args.wandb_project,
                    "--wandb-group",
                    wandb_group,
                ]
            )
            if args.wandb_entity:
                eval_cmd.extend(["--wandb-entity", args.wandb_entity])
        run_step(eval_cmd, repo_root, log_path)
        update("done", status="complete", current_checkpoint=None)

    except Exception as exc:
        update("failed", status="failed", error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
