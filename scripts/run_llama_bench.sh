#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "usage: $0 BIN_DIR MODEL_GGUF [OUTPUT_LOG]" >&2
    exit 2
fi

BIN_DIR="$1"
MODEL="$2"
OUTPUT_LOG="${3:-benchmarks/run_$(date +%Y%m%d_%H%M%S).log}"
BENCH="${BIN_DIR}/llama-bench"

if [ ! -x "$BENCH" ]; then
    echo "llama-bench not executable: $BENCH" >&2
    exit 2
fi

if [ ! -f "$MODEL" ]; then
    echo "model file not found: $MODEL" >&2
    exit 2
fi

mkdir -p "$(dirname "$OUTPUT_LOG")"

unset FAIRY2I_CUDA_FORCE_BF16_FALLBACK
unset FAIRY2I_CUDA_USE_K3_SPMMA FAIRY2I_CUDA_K3_ROW4 FAIRY2I_CUDA_K3_GPB
unset FAIRY2I_CUDA_TG_ROW4 FAIRY2I_CUDA_TG_SMEM_CODE4
unset FAIRY2I_CUDA_USE_TG_MULTI_TOKEN FAIRY2I_CUDA_TG_SPLITK_K4
unset FAIRY2I_CUDA_TG_SPLITK_S4 FAIRY2I_CUDA_TG_CODE4_PREFETCH
unset FAIRY2I_CUDA_TG_STAGE_INTERLEAVE FAIRY2I_CUDA_TG_L2_PREFETCH

{
    echo "date: $(date -Iseconds 2>/dev/null || date)"
    echo "host: $(hostname)"
    echo "model: $MODEL"
    echo "bench: $BENCH"
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
    echo
    echo "=== pp512 warmup ==="
    "$BENCH" -m "$MODEL" -ngl 999 -p 512 -n 0 -r 2
    echo
    echo "=== pp512 measured ==="
    "$BENCH" -m "$MODEL" -ngl 999 -p 512 -n 0 -r 5
    echo
    echo "=== tg256 measured ==="
    "$BENCH" -m "$MODEL" -ngl 999 -p 0 -n 256 -r 5
} 2>&1 | tee "$OUTPUT_LOG"
