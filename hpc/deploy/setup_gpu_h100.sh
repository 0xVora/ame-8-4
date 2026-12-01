#!/usr/bin/env bash
# ==============================================================================
# One-Click Multi-GPU H100 SXM (4x-8x 80GB) Setup, Self-Test & Production Launch
# Target Providers: RunPod / Vast.ai / Lambda Labs (Ubuntu 22.04/24.04 + CUDA 12.x)
#
# Usage:
#   # 1) Interactive setup + mandatory self-test + launch default campaign in tmux:
#   bash hpc/deploy/setup_gpu_h100.sh
#
#   # 2) Custom mode / sweeps / batch-per-gpu:
#   MODE=k5_orb4 BATCH_PER_GPU=128 SWEEPS=250000 bash hpc/deploy/setup_gpu_h100.sh
#
#   # 3) Package checkpoints & eureka certificates for download:
#   bash hpc/deploy/setup_gpu_h100.sh --backup
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

BACKUP_DIR="${REPO_ROOT}/backups"
mkdir -p "${BACKUP_DIR}" "${REPO_ROOT}/checkpoints" "${REPO_ROOT}/logs"

if [[ "${1:-}" == "--backup" ]]; then
    STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
    ARCHIVE="${BACKUP_DIR}/ame84_gpu_results_${STAMP}.tar.gz"
    tar -czf "${ARCHIVE}" \
        certificates/eureka_* \
        certificates/rrr_v2_selftest_benchmark.json \
        checkpoints/ \
        logs/ 2>/dev/null || tar -czf "${ARCHIVE}" certificates/ logs/
    echo "[BACKUP READY] ${ARCHIVE}"
    exit 0
fi

echo "=== [1/5] Inspecting GPU Node & System Dependencies ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found. Run this script on an NVIDIA GPU instance (e.g. 4x-8x H100 SXM 80GB)."
    exit 1
fi

nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv
NGPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')"
echo "Detected NGPU = ${NGPU}"

if command -v apt-get >/dev/null 2>&1; then
    if ! command -v tmux >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1; then
        sudo apt-get update -qq || apt-get update -qq
        sudo apt-get install -y -qq build-essential tmux git rsync || apt-get install -y -qq build-essential tmux git rsync
    fi
fi

echo "=== [2/5] Setting Up Python Environment ==="
if [[ ! -d ".venv_hpc" ]]; then
    python3 -m venv --system-site-packages .venv_hpc
fi
source .venv_hpc/bin/activate
python3 -m pip install --upgrade pip -q
# Keep system CUDA PyTorch if already >=2.2 with CUDA enabled; install remaining scientific packages:
python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA PyTorch missing'" 2>/dev/null \
    || python3 -m pip install torch --index-url https://download.pytorch.org/whl/cu124
python3 -m pip install -q "numpy>=1.26" "scipy>=1.12" "sympy>=1.12" "mpmath>=1.3" "clarabel>=0.9" "cvxpy>=1.5" "z3-solver>=4.12"

echo "=== [3/5] Running Mandatory RRR v2 Polar Express & Exact Recovery Self-Test ==="
PYTHONPATH="${REPO_ROOT}" python3 hpc/run_multi_gpu_rrr_v2.py --self-test

if [[ "${1:-}" == "--setup-only" ]]; then
    echo "[SETUP COMPLETE] Environment & self-test verified. Ready for manual launch."
    exit 0
fi

MODE="${MODE:-complex}"
BATCH_PER_GPU="${BATCH_PER_GPU:-128}"
SWEEPS="${SWEEPS:-250000}"
BETA="${BETA:-0.82}"
HOP_EVERY="${HOP_EVERY:-1000}"
CKPT_EVERY="${CKPT_EVERY:-1000}"
SESSION_NAME="ame84_rrr_${MODE}"
LOG_FILE="${REPO_ROOT}/logs/rrr_v2_${MODE}_$(date -u +%Y%m%dT%H%M%SZ).log"
CKPT_DIR="${REPO_ROOT}/checkpoints/rrr_v2_${MODE}"

echo "=== [4/5] Launching ${NGPU}x GPU Tensor Core RRR v2 in tmux session '${SESSION_NAME}' ==="
echo "  Mode          : ${MODE}"
echo "  GPUs          : ${NGPU} (Total parallel 35-cut trajectories = $((NGPU * BATCH_PER_GPU)))"
echo "  Sweeps        : ${SWEEPS}"
echo "  Checkpoint Dir: ${CKPT_DIR}"
echo "  Log File      : ${LOG_FILE}"

tmux kill-session -t "${SESSION_NAME}" 2>/dev/null || true
tmux new-session -d -s "${SESSION_NAME}" bash -lc "
    cd '${REPO_ROOT}' && source .venv_hpc/bin/activate && \
    export PYTHONPATH='${REPO_ROOT}' && \
    export OMP_NUM_THREADS=4 && \
    torchrun --standalone --nproc_per_node=${NGPU} hpc/run_multi_gpu_rrr_v2.py \
        --mode '${MODE}' \
        --polar-backend polar_express \
        --batch-per-gpu ${BATCH_PER_GPU} \
        --sweeps ${SWEEPS} \
        --beta ${BETA} \
        --log-every 50 \
        --hop-every ${HOP_EVERY} \
        --ckpt-every ${CKPT_EVERY} \
        --checkpoint-dir '${CKPT_DIR}' \
        --resume 2>&1 | tee '${LOG_FILE}'
"

echo "=== [5/5] Production Search Running ==="
echo "  Attach live log : tmux attach -t ${SESSION_NAME}"
echo "  Tail log file   : tail -f ${LOG_FILE}"
echo "  Check eureka    : ls -la certificates/eureka_*"
echo "  Create backup   : bash hpc/deploy/setup_gpu_h100.sh --backup"
