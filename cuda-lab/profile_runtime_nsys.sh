#!/usr/bin/env bash
set -euo pipefail

if ! command -v nsys >/dev/null 2>&1 && [ -x /usr/local/cuda/bin/nsys ]; then
    export PATH="/usr/local/cuda/bin:${PATH}"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-${SCRIPT_DIR}/results}"

mkdir -p "${OUT_DIR}"

for workload in small8 square4; do
    report="${OUT_DIR}/nsys-${workload}"
    nsys profile \
        --trace=cuda \
        --cuda-graph-trace=node \
        --sample=none \
        --cpuctxsw=none \
        --capture-range=cudaProfilerApi \
        --capture-range-end=stop \
        --force-overwrite=true \
        -o "${report}" \
        "${SCRIPT_DIR}/phase_runtime_lab" \
        --workload "${workload}" \
        --profile-only \
        > "${OUT_DIR}/nsys-${workload}-run.txt" 2>&1
    nsys stats \
        --force-export=true \
        --report cuda_api_sum,cuda_gpu_kern_sum \
        "${report}.nsys-rep" \
        > "${OUT_DIR}/nsys-${workload}-summary.txt"
done
