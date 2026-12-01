#!/usr/bin/env bash
# ==============================================================================
# One-Click High-Memory CPU + MOSEK 10.2+ Setup, Self-Test & SDP Launch Script
# Target Providers: AWS (r7i.16xlarge / r7i.24xlarge / r7i.32xlarge),
#                   GCP (m3-ultramem-64), Hetzner Dedicated (512GB-1TB RAM)
#
# Prerequisites:
#   Request a free 30-day MOSEK Trial License (https://www.mosek.com/products/trial/)
#   and place `mosek.lic` at `~/mosek/mosek.lic` (or export MOSEKLM_LICENSE_FILE=/path/to/mosek.lic).
#
# Usage:
#   # 1) Setup + C++17 compile + Soundness Self-Tests + Launch Stage-1 Pilot:
#   TRACK=spo_l3 bash hpc/deploy/setup_cpu_mosek.sh
#
#   # 2) Launch Full n = 8 3-Copy KKT + T3-PPT Sweep (requires >= 768 GB RAM):
#   TRACK=3copy_n8 bash hpc/deploy/setup_cpu_mosek.sh
#
#   # 3) Bundle all JSON/LDL^T certificates for local zero-error verification:
#   bash hpc/deploy/setup_cpu_mosek.sh --backup
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

BACKUP_DIR="${REPO_ROOT}/backups"
mkdir -p "${BACKUP_DIR}" "${REPO_ROOT}/logs"

if [[ "${1:-}" == "--backup" ]]; then
    STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
    ARCHIVE="${BACKUP_DIR}/ame84_cpu_sdp_results_${STAMP}.tar.gz"
    tar -czf "${ARCHIVE}" \
        certificates/hpc_* \
        certificates/spo_* \
        logs/ 2>/dev/null || tar -czf "${ARCHIVE}" certificates/ logs/
    echo "[BACKUP READY] ${ARCHIVE}"
    exit 0
fi

echo "=== [1/5] Inspecting CPU / RAM & Installing C++17 Toolchain ==="
NTHREADS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 32)"
if [[ -f /proc/meminfo ]]; then
    MEM_GB="$(awk '/MemTotal/ {printf "%.1f", $2/1024/1024}' /proc/meminfo)"
else
    MEM_GB="unknown"
fi
echo "Detected vCPUs = ${NTHREADS} | Total RAM = ${MEM_GB} GiB"

if command -v apt-get >/dev/null 2>&1; then
    if ! command -v g++ >/dev/null 2>&1 || ! command -v tmux >/dev/null 2>&1; then
        sudo apt-get update -qq || apt-get update -qq
        sudo apt-get install -y -qq build-essential g++ python3-venv python3-dev tmux git rsync \
            || apt-get install -y -qq build-essential g++ python3-venv python3-dev tmux git rsync
    fi
fi

echo "=== [2/5] Setting Up Python Virtualenv & MOSEK Optimizer ==="
if [[ ! -d ".venv_mosek" ]]; then
    python3 -m venv .venv_mosek
fi
source .venv_mosek/bin/activate
python3 -m pip install --upgrade pip -q
python3 -m pip install -q -r hpc/deploy/requirements_cpu_mosek.txt

export MOSEKLM_LICENSE_FILE="${MOSEKLM_LICENSE_FILE:-$HOME/mosek/mosek.lic}"
if [[ ! -f "${MOSEKLM_LICENSE_FILE}" ]]; then
    echo "WARNING: MOSEK license file not found at ${MOSEKLM_LICENSE_FILE}."
    echo "  -> Obtain a free 30-day trial at https://www.mosek.com/products/trial/"
    echo "  -> Upload mosek.lic to ~/mosek/mosek.lic (or export MOSEKLM_LICENSE_FILE=/path/to/mosek.lic)."
    SOLVER_USE="clarabel"
else
    echo "Found MOSEK license at ${MOSEKLM_LICENSE_FILE} — verifying MOSEK SDP license checkout..."
    python3 -c "import mosek; env = mosek.Env(); t = env.Task(0,0); t.appendbarvars([1]); t.putbarcblocktriplet([0],[0],[0],[1.0]); t.appendcons(1); t.putbarablocktriplet([0],[0],[0],[0],[1.0]); t.putconbound(0, mosek.boundkey.fx, 1.0, 1.0); t.optimize(); print('[MOSEK SDP LICENSE OK]', t.getsolsta(mosek.soltype.itr))"
    SOLVER_USE="mosek"
fi

echo "=== [3/5] Compiling C++17 Mackey Sparse 3-Copy Kernel & Running Mandatory Self-Tests ==="
PYTHONPATH="${REPO_ROOT}" python3 hpc/run_mosek_spo_744_sdp.py --code 714_2 --level 1 --solver "${SOLVER_USE}" --threads "${NTHREADS}"
PYTHONPATH="${REPO_ROOT}" python3 hpc/run_mosek_spo_744_sdp.py --code 543_4 --level 2 --solver "${SOLVER_USE}" --threads "${NTHREADS}"
PYTHONPATH="${REPO_ROOT}" python3 hpc/run_mosek_3copy_kkt_ame84_sdp.py --n-sites 3 --solver "${SOLVER_USE}" --threads "${NTHREADS}" --t-min 7.0 --t-max 9.90 --t-steps 2

if [[ "${1:-}" == "--setup-only" ]]; then
    echo "[SETUP COMPLETE] C++17 builder & ${SOLVER_USE} verified."
    exit 0
fi

TRACK="${TRACK:-spo_l3}"
THREADS_USE="${THREADS:-$NTHREADS}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
SESSION_NAME="ame84_${TRACK}"
LOG_FILE="${REPO_ROOT}/logs/${TRACK}_${STAMP}.log"

echo "=== [4/5] Launching Track '${TRACK}' (${SOLVER_USE}, ${THREADS_USE} threads) in tmux '${SESSION_NAME}' ==="
tmux kill-session -t "${SESSION_NAME}" 2>/dev/null || true

if [[ "${TRACK}" == "spo_l3" ]]; then
    OUT_JSON="certificates/hpc_spo_744_level3_${STAMP}.json"
    CMD_RUN="python3 hpc/run_mosek_spo_744_sdp.py --code 744_4 --level 3 --include-nonaligned --include-so6-plucker --solver ${SOLVER_USE} --threads ${THREADS_USE} --extract-rational-cert --out ${OUT_JSON}"
elif [[ "${TRACK}" == "3copy_n6" ]]; then
    OUT_JSON="certificates/hpc_3copy_n6_${STAMP}.json"
    CMD_RUN="python3 hpc/run_mosek_3copy_kkt_ame84_sdp.py --n-sites 6 --enforce-ame --solver ${SOLVER_USE} --threads ${THREADS_USE} --t-min 64.0 --t-max 580.0 --t-steps 6 --out ${OUT_JSON}"
elif [[ "${TRACK}" == "3copy_n8" ]]; then
    OUT_JSON="certificates/hpc_3copy_ame84_n8_${STAMP}.json"
    CMD_RUN="python3 hpc/run_mosek_3copy_kkt_ame84_sdp.py --n-sites 8 --enforce-ame --solver ${SOLVER_USE} --threads ${THREADS_USE} --t-min 365.7142857 --t-max 8720.0 --t-steps 25 --out ${OUT_JSON}"
else
    echo "Unknown TRACK='${TRACK}'. Supported: spo_l3 | 3copy_n6 | 3copy_n8"
    exit 1
fi

tmux new-session -d -s "${SESSION_NAME}" bash -lc "
    cd '${REPO_ROOT}' && source .venv_mosek/bin/activate && \
    export PYTHONPATH='${REPO_ROOT}' && \
    export MOSEKLM_LICENSE_FILE='${MOSEKLM_LICENSE_FILE}' && \
    ${CMD_RUN} 2>&1 | tee '${LOG_FILE}'
"

echo "=== [5/5] SDP Solver Running ==="
echo "  Attach live log : tmux attach -t ${SESSION_NAME}"
echo "  Tail log file   : tail -f ${LOG_FILE}"
echo "  Output JSON     : ${OUT_JSON}"
echo "  Create backup   : bash hpc/deploy/setup_cpu_mosek.sh --backup"
