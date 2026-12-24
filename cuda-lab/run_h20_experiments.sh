#!/usr/bin/env bash
set -euo pipefail

if ! command -v nvcc >/dev/null 2>&1 && [ -x /usr/local/cuda/bin/nvcc ]; then
    export PATH="/usr/local/cuda/bin:${PATH}"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-${SCRIPT_DIR}/results}"
CUDA_ARCH="${CUDA_ARCH:-90}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"
HOST="$(hostname -s)"

mkdir -p "${OUT_DIR}"

make -C "${SCRIPT_DIR}" clean
make -C "${SCRIPT_DIR}" CUDA_ARCH="${CUDA_ARCH}" \
    phase_gemv_lab phase_runtime_lab phase_scheduler_lab
make -C "${SCRIPT_DIR}" cpu-test

{
    date -u '+utc=%Y-%m-%dT%H:%M:%SZ'
    printf 'host=%s cuda_visible_devices=%s cuda_arch=sm_%s\n' \
        "${HOST}" "${GPU}" "${CUDA_ARCH}"
    nvidia-smi -i "${GPU}" \
        --query-gpu=index,name,driver_version,memory.total,utilization.gpu,memory.used \
        --format=csv,noheader
    nvcc --version | tail -n 2
} | tee "${OUT_DIR}/environment.txt"

run_shape() {
    local m="$1"
    local k="$2"
    local warmup="$3"
    local iters="$4"
    local output="${OUT_DIR}/${HOST}-gpu${GPU}-m${m}-k${k}.txt"

    "${SCRIPT_DIR}/phase_gemv_lab" \
        --m "${m}" \
        --k "${k}" \
        --warmup "${warmup}" \
        --iters "${iters}" \
        | tee "${output}"
}

# Small smoke shape first: fast correctness gate.
run_shape 1024 1024 20 100

# Layer-like shapes with different row/K working sets.
run_shape 4096 4096 20 300
run_shape 11008 4096 20 300

# Exceeds common Hopper L2 capacities so HBM behavior is visible.
run_shape 16384 4096 10 200

{
    date -u '+utc=%Y-%m-%dT%H:%M:%SZ'
    printf 'host=%s cuda_visible_devices=%s runtime_workload=all\n' \
        "${HOST}" "${GPU}"
    nvidia-smi -i "${GPU}" \
        --query-gpu=index,name,driver_version,memory.total,utilization.gpu,memory.used \
        --format=csv,noheader
} | tee "${OUT_DIR}/runtime-environment.txt"

"${SCRIPT_DIR}/phase_runtime_lab" --workload all --warmup 30 --iters 300 \
    | tee "${OUT_DIR}/${HOST}-gpu${GPU}-runtime.txt"

"${SCRIPT_DIR}/phase_scheduler_lab" \
    --max-requests 8 --warmup 10 --samples 30 \
    | tee "${OUT_DIR}/${HOST}-gpu${GPU}-scheduler.txt"
