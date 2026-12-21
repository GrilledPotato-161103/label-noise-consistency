#!/usr/bin/env bash
# End-to-end resumable Linux launcher for:
#   Stage 0 (auto if missing): Train ResNet-18 backbone on CIFAR-10 (native 32x32 stem)
#   Stage 1: Select 1/2^n dyadic checkpoints + cache CIFAR-100 Global RMS=1 scales
#   Stage 2: Cache 512-dim FP32 features + train untouched EBOMLC on CIFAR-100 (logged to W&B)
#   Stage 3: Concept decomposition, matched baselines & W&B stride summary table
#
# Usage:
#   chmod +x scripts/launch_cifar10_to_cifar100.sh
#   ./scripts/launch_cifar10_to_cifar100.sh
#   ./scripts/launch_cifar10_to_cifar100.sh --noise-type superclass --flip-percent 40 --gpu 0
#   ./scripts/launch_cifar10_to_cifar100.sh --foreground --no-wandb

set -euo pipefail

# Defaults
NOISE_TYPE="symmetric"
FLIP_PERCENT="40"
EPOCHS="100"
BACKBONE_EPOCHS="100"
BACKBONE_BATCH_SIZE="128"
BACKBONE_LR="0.1"
NUM_WORKERS="4"
SEED="42"
DATA_DIR="data"
ACCELERATOR="gpu"
GPU_ID=""
WANDB_ENABLED="1"
WANDB_PROJECT="label-noise-consistency"
WANDB_GROUP=""
WANDB_ENTITY="${WANDB_ENTITY:-}"
DETACH="1"

usage() {
  cat <<'EOF'
Usage: scripts/launch_cifar10_to_cifar100.sh [OPTIONS]

Options:
  --noise-type TYPE         CIFAR-100 noise mode: symmetric | superclass (default: symmetric)
  --flip-percent PCT        Label flip percentage 0..100 (default: 40)
  --epochs N                EBOMLC training epochs per checkpoint (default: 100)
  --backbone-epochs N       CIFAR-10 ResNet-18 epochs if backbone not yet trained (default: 100)
  --backbone-batch-size N   CIFAR-10 backbone batch size (default: 128)
  --backbone-lr LR          CIFAR-10 backbone initial LR (default: 0.1)
  --num-workers N           DataLoader workers for backbone training (default: 4)
  --seed N                  Random seed (default: 42)
  --data-dir DIR            Dataset & cache root directory (default: data)
  --accelerator DEV         Lightning accelerator: gpu | cpu (default: gpu)
  --gpu ID                  Set CUDA_VISIBLE_DEVICES=ID (e.g. 0)
  --wandb-project NAME      W&B project name (default: label-noise-consistency)
  --wandb-group NAME        W&B group name (default: auto-generated)
  --wandb-entity NAME       W&B entity/team (default: $WANDB_ENTITY)
  --no-wandb                Disable Weights & Biases logging
  --foreground              Run in foreground (for tmux / Slurm) instead of nohup background
  -h, --help                Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --noise-type)          NOISE_TYPE="$2"; shift 2 ;;
    --flip-percent)        FLIP_PERCENT="$2"; shift 2 ;;
    --epochs)              EPOCHS="$2"; shift 2 ;;
    --backbone-epochs)     BACKBONE_EPOCHS="$2"; shift 2 ;;
    --backbone-batch-size) BACKBONE_BATCH_SIZE="$2"; shift 2 ;;
    --backbone-lr)         BACKBONE_LR="$2"; shift 2 ;;
    --num-workers)         NUM_WORKERS="$2"; shift 2 ;;
    --seed)                SEED="$2"; shift 2 ;;
    --data-dir)            DATA_DIR="$2"; shift 2 ;;
    --accelerator)         ACCELERATOR="$2"; shift 2 ;;
    --gpu)                 GPU_ID="$2"; shift 2 ;;
    --wandb-project)       WANDB_PROJECT="$2"; shift 2 ;;
    --wandb-group)         WANDB_GROUP="$2"; shift 2 ;;
    --wandb-entity)        WANDB_ENTITY="$2"; shift 2 ;;
    --no-wandb)            WANDB_ENABLED="0"; shift ;;
    --foreground)          DETACH="0"; shift ;;
    -h|--help)             usage; exit 0 ;;
    *)                     echo "Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

BACKBONE_DIR="outputs/cifar10_resnet18_seed${SEED}"
OUTPUT_ROOT="outputs/cifar10_to_cifar100_stride_seed${SEED}"
mkdir -p "${OUTPUT_ROOT}"

if [[ -n "${GPU_ID}" ]]; then
  export CUDA_VISIBLE_DEVICES="${GPU_ID}"
fi

# Prefer repository Conda env at ./venv per AGENTS.md; fall back to active python if absent.
if [[ -d "${REPO_ROOT}/venv" ]] && command -v conda >/dev/null 2>&1; then
  PYTHON_CMD=(conda run --no-capture-output --prefix "${REPO_ROOT}/venv" python)
elif [[ -x "${REPO_ROOT}/venv/bin/python" ]]; then
  PYTHON_CMD=("${REPO_ROOT}/venv/bin/python")
else
  PYTHON_CMD=(python3)
fi

PIPELINE_ARGS=(
  scripts/run_cifar10_to_cifar100_pipeline.py
  --backbone-run-dir "${BACKBONE_DIR}"
  --output-root "${OUTPUT_ROOT}"
  --data-dir "${DATA_DIR}"
  --noise-type "${NOISE_TYPE}"
  --flip-percent "${FLIP_PERCENT}"
  --epochs "${EPOCHS}"
  --backbone-epochs "${BACKBONE_EPOCHS}"
  --backbone-batch-size "${BACKBONE_BATCH_SIZE}"
  --backbone-lr "${BACKBONE_LR}"
  --backbone-num-workers "${NUM_WORKERS}"
  --seed "${SEED}"
  --accelerator "${ACCELERATOR}"
)

if [[ "${WANDB_ENABLED}" == "1" ]]; then
  PIPELINE_ARGS+=(--wandb --wandb-project "${WANDB_PROJECT}")
  if [[ -n "${WANDB_GROUP}" ]]; then
    PIPELINE_ARGS+=(--wandb-group "${WANDB_GROUP}")
  fi
  if [[ -n "${WANDB_ENTITY}" ]]; then
    PIPELINE_ARGS+=(--wandb-entity "${WANDB_ENTITY}")
  fi
fi

if [[ "${DETACH}" == "0" ]]; then
  echo "Running pipeline in foreground (repo: ${REPO_ROOT})..."
  exec "${PYTHON_CMD[@]}" "${PIPELINE_ARGS[@]}"
fi

LAUNCHER_LOG="${OUTPUT_ROOT}/launcher.log"
PID_FILE="${OUTPUT_ROOT}/launcher.pid"

nohup "${PYTHON_CMD[@]}" "${PIPELINE_ARGS[@]}" >"${LAUNCHER_LOG}" 2>&1 < /dev/null &
LAUNCHER_PID=$!
echo "${LAUNCHER_PID}" > "${PID_FILE}"

echo "Launched detached pipeline (PID: ${LAUNCHER_PID}, W&B: ${WANDB_ENABLED})."
echo "  Launcher log : ${LAUNCHER_LOG}"
echo "  Pipeline log : ${OUTPUT_ROOT}/pipeline.log"
echo "  PID file     : ${PID_FILE}"
echo ""
echo "Inspect progress anytime:"
echo "  ${PYTHON_CMD[*]} scripts/inspect_stride_pipeline.py --output-root ${OUTPUT_ROOT} --backbone-run-dir ${BACKBONE_DIR} --tail 15"
echo "Live watch mode (every 15s):"
echo "  ${PYTHON_CMD[*]} scripts/inspect_stride_pipeline.py --output-root ${OUTPUT_ROOT} --backbone-run-dir ${BACKBONE_DIR} --watch 15"
echo "Stop background run:"
echo "  kill \$(cat ${PID_FILE})"
