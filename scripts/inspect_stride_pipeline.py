"""Live status inspector for the detached CIFAR-10 -> 1/2^n stride -> CIFAR-100 EBOMLC pipeline.

Usage:
    # One-shot snapshot:
    conda run --no-capture-output --prefix ./venv python scripts/inspect_stride_pipeline.py

    # Tail the last 25 log lines too:
    conda run --no-capture-output --prefix ./venv python scripts/inspect_stride_pipeline.py --tail 25

    # Live refreshing dashboard every 15s (Ctrl+C to exit):
    conda run --no-capture-output --prefix ./venv python scripts/inspect_stride_pipeline.py --watch 15
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def is_pid_alive(pid: int | None) -> bool:
    """Check whether a process ID is currently alive on Windows or POSIX."""
    if pid is None or pid <= 0:
        return False
    if os.name == "nt":
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _last_jsonl_row(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return json.loads(lines[-1]) if lines else None
    except (OSError, json.JSONDecodeError):
        return None


def _fmt(value: float | None, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value:.{digits}f}"


def render_report(output_root: Path, backbone_dir: Path, tail_lines: int) -> str:
    """Build a concise human-readable terminal snapshot of the detached pipeline."""
    lines: list[str] = []
    status_path = output_root / "pipeline_status.json"
    log_path = output_root / "pipeline.log"
    manifest_path = backbone_dir / "selected" / "CheckpointManifest.json"
    ebomlc_runs_dir = output_root / "ebomlc_runs"
    analysis_path = output_root / "stride_transfer_analysis.json"

    status = _read_json(status_path)
    lines.append("=" * 88)
    lines.append("DETACHED PIPELINE INSPECTOR  |  CIFAR-10 ResNet-18 (1/2^n) -> CIFAR-100 EBOMLC")
    lines.append("=" * 88)

    if status is None:
        lines.append(f"Pipeline status file not found yet: {status_path}")
    else:
        pid = status.get("pid")
        alive = is_pid_alive(pid)
        state = status.get("status", "unknown")
        if state == "running" and not alive:
            state = "stopped_unexpectedly (PID not alive)"
        elapsed_min = float(status.get("elapsed_seconds", 0.0)) / 60.0
        cfg = status.get("config", {})
        lines.append(
            f"State: {state.upper()}  |  PID: {pid} ({'ALIVE' if alive else 'EXITED'})  |  "
            f"Stage: {status.get('stage')}  |  Elapsed: {elapsed_min:.1f} min"
        )
        lines.append(
            f"Config: noise={cfg.get('noise_type')} ({cfg.get('flip_percent')}%), "
            f"epochs={cfg.get('epochs')}, seed={cfg.get('seed')}, "
            f"done={len(status.get('completed_checkpoints', []))}/{status.get('total_checkpoints', '?')}, "
            f"active={status.get('current_checkpoint') or '-'}"
        )
        if status.get("error"):
            lines.append(f"ERROR: {status['error']}")

    # Backbone summary
    bb_meta = _read_json(backbone_dir / "run_metadata.json")
    if bb_meta:
        lines.append(
            f"Backbone (CIFAR-10 ResNet-18, stem={bb_meta.get('stem')}): "
            f"best_val={_fmt(bb_meta.get('best_cifar10_val_acc'))}, "
            f"test={_fmt(bb_meta.get('final_cifar10_test_acc'))}"
        )

    # Selected 1/2^n checkpoints & live EBOMLC progress
    manifest = _read_json(manifest_path)
    if manifest is None:
        tar_path = Path("data/cifar-100-python.tar.gz")
        tar_mb = (tar_path.stat().st_size / (1024 * 1024)) if tar_path.is_file() else 0.0
        lines.append(
            f"\n[Stage 1 in progress] Waiting for CheckpointManifest.json "
            f"(data/cifar-100-python.tar.gz = {tar_mb:.1f} / 161.2 MB)"
        )
    else:
        lines.append("\nSelected 1/2^n Checkpoints & Live CIFAR-100 EBOMLC Progress:")
        header = (
            f"{'ID':<7} {'Ep':>4} {'C10_Val':>8} {'RMS':>7} {'Scale':>7} | "
            f"{'Status':<11} {'EpNow':>6} {'ValAcc':>7} {'BestVal':>8} {'TestAcc':>8} {'CorrAcc':>8}"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for entry in manifest["checkpoints"]:
            if entry.get("duplicate_of") is not None:
                continue
            ckpt_id = str(entry["checkpoint_id"])
            rdir = ebomlc_runs_dir / ckpt_id
            rstat = _read_json(rdir / "run_status.json")
            last_ep = _last_jsonl_row(rdir / "epoch_progress.jsonl")
            tsum = _read_json(rdir / "training_summary.json")
            tres = _read_json(rdir / "test_results.json")

            run_state = (rstat or {}).get("status", "pending")
            ep_now = str((rstat or {}).get("completed_epochs", 0))
            if rstat and rstat.get("target_epochs"):
                ep_now = f"{rstat['completed_epochs']}/{rstat['target_epochs']}"
            val_acc = (last_ep or {}).get("val/acc")
            corr_acc = (last_ep or {}).get("correction/corrected_accuracy")
            best_val = (tsum or {}).get("best_validation_accuracy")
            test_acc = (tres or {}).get("accuracy")

            lines.append(
                f"{ckpt_id:<7} {int(entry['epoch']):>4} {_fmt(entry.get('actual_val_acc')):>8} "
                f"{_fmt(entry.get('downstream_train_rms'), 3):>7} "
                f"{_fmt(entry.get('feature_scale'), 3):>7} | "
                f"{run_state:<11} {ep_now:>6} {_fmt(val_acc):>7} {_fmt(best_val):>8} "
                f"{_fmt(test_acc):>8} {_fmt(corr_acc):>8}"
            )

    # Final concept decomposition & baseline summary
    analysis = _read_json(analysis_path)
    if analysis and analysis.get("results"):
        lines.append("\nConcept Decomposition, Baselines & Post-Hoc w/a Summary (CIFAR-100):")
        header2 = (
            f"{'ID':<7} {'r_eff':>6} {'NC1':>6} {'NMF_R2':>7} {'Oracle':>7} "
            f"{'Anchor':>7} {'ERM':>7} {'EBOMLC':>7} {'Ret_R':>6} {'Recov':>6} {'AUROC':>6} {'DCCA':>6}"
        )
        lines.append(header2)
        lines.append("-" * len(header2))
        for row in analysis["results"]:
            g = row.get("geometry", {})
            b = row.get("baselines", {})
            eb = row.get("ebomlc_best") or {}
            lines.append(
                f"{row['checkpoint_id']:<7} {_fmt(g.get('effective_rank'), 1):>6} "
                f"{_fmt(g.get('nc1_cifar100_val'), 2):>6} {_fmt(g.get('nmf_val_r2'), 3):>7} "
                f"{_fmt(b.get('oracle_linear', {}).get('best_test_acc')):>7} "
                f"{_fmt(b.get('anchor_linear', {}).get('best_test_acc')):>7} "
                f"{_fmt(b.get('noisy_erm', {}).get('best_test_acc')):>7} "
                f"{_fmt(eb.get('test_acc')):>7} "
                f"{_fmt(eb.get('chance_adj_retention_R'), 3):>6} "
                f"{_fmt(eb.get('a_corrupted_recovery_recall'), 3):>6} "
                f"{_fmt(eb.get('a_noise_detection_auroc'), 3):>6} "
                f"{_fmt(eb.get('a_dcca'), 3):>6}"
            )

    # Optional log tail
    if tail_lines > 0 and log_path.is_file():
        lines.append(f"\n--- Last {tail_lines} lines of {log_path} ---")
        raw_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        lines.extend(raw_lines[-tail_lines:])

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect live progress of the detached CIFAR-10 -> CIFAR-100 EBOMLC pipeline."
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="outputs/cifar10_to_cifar100_stride_seed42",
    )
    parser.add_argument(
        "--backbone-run-dir",
        type=str,
        default="outputs/cifar10_resnet18_seed42",
    )
    parser.add_argument(
        "--tail",
        type=int,
        default=10,
        help="Number of trailing lines of pipeline.log to display (0 to hide).",
    )
    parser.add_argument(
        "--watch",
        type=float,
        default=0.0,
        help="If > 0, refresh continuously every N seconds until Ctrl+C.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    backbone_dir = Path(args.backbone_run_dir)

    if args.watch <= 0:
        print(render_report(output_root, backbone_dir, args.tail))
        return

    try:
        while True:
            os.system("cls" if os.name == "nt" else "clear")
            print(render_report(output_root, backbone_dir, args.tail))
            print(f"\n[Refreshing every {args.watch:g}s — press Ctrl+C to exit]", flush=True)
            time.sleep(args.watch)
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
