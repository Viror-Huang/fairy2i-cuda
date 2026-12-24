#!/usr/bin/env bash
set -euo pipefail

echo "host: $(hostname)"
echo "kernel: $(uname -a)"
echo "cpu_count: $(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo unknown)"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap \
        --format=csv,noheader
else
    echo "nvidia-smi: not found"
fi

if command -v nvcc >/dev/null 2>&1; then
    nvcc --version | tail -n 3
elif [ -x /usr/local/cuda/bin/nvcc ]; then
    /usr/local/cuda/bin/nvcc --version | tail -n 3
else
    echo "nvcc: not found"
fi

for tool in cmake g++; do
    if command -v "$tool" >/dev/null 2>&1; then
        "$tool" --version | head -n 1
    else
        echo "${tool}: not found"
    fi
done
