#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "usage: $0 BIN_DIR MODEL_GGUF [OUTPUT_DIR]" >&2
    exit 2
fi

BIN_DIR="$1"
MODEL="$2"
OUT_DIR="${3:-benchmarks/env_sweep_$(date +%Y%m%d_%H%M%S)}"
BENCH="${BIN_DIR}/llama-bench"
REPEATS="${REPEATS:-3}"

if [ ! -x "$BENCH" ]; then
    echo "llama-bench not executable: $BENCH" >&2
    exit 2
fi

if [ ! -f "$MODEL" ]; then
    echo "model file not found: $MODEL" >&2
    exit 2
fi

mkdir -p "$OUT_DIR"

unset FAIRY2I_CUDA_FORCE_BF16_FALLBACK
unset FAIRY2I_CUDA_USE_K3_SPMMA FAIRY2I_CUDA_K3_ROW4 FAIRY2I_CUDA_K3_GPB
unset FAIRY2I_CUDA_TG_ROW4 FAIRY2I_CUDA_TG_SMEM_CODE4
unset FAIRY2I_CUDA_USE_TG_MULTI_TOKEN FAIRY2I_CUDA_TG_SPLITK_K4
unset FAIRY2I_CUDA_TG_SPLITK_S4 FAIRY2I_CUDA_TG_CODE4_PREFETCH
unset FAIRY2I_CUDA_TG_STAGE_INTERLEAVE FAIRY2I_CUDA_TG_L2_PREFETCH

run_case() {
    local label="$1"
    local test_kind="$2"
    shift 2

    local output="${OUT_DIR}/${label}.log"
    local args=()
    if [ "$test_kind" = "pp" ]; then
        args=(-p 512 -n 0 -r "$REPEATS")
    else
        args=(-p 0 -n 256 -r "$REPEATS")
    fi

    env "$@" "$BENCH" -m "$MODEL" -ngl 999 "${args[@]}" > "$output" 2>&1
    local row
    row="$(grep '^| fairy2i' "$output" | tail -n 1 || true)"
    printf '%-20s %s\n' "$label" "$row"
}

echo "model=$MODEL repeats=$REPEATS host=$(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo
echo "=== prefill pp512 ==="
run_case pp_default             pp
run_case pp_gpb1                pp FAIRY2I_CUDA_K3_GPB=1
run_case pp_gpb2                pp FAIRY2I_CUDA_K3_GPB=2
run_case pp_gpb4                pp FAIRY2I_CUDA_K3_GPB=4
run_case pp_row4                pp FAIRY2I_CUDA_K3_ROW4=1
run_case pp_k3_off              pp FAIRY2I_CUDA_USE_K3_SPMMA=0

echo
echo "=== decode tg256 ==="
run_case tg_default             tg
run_case tg_splitk_k4           tg FAIRY2I_CUDA_TG_SPLITK_K4=1
run_case tg_splitk_s4           tg FAIRY2I_CUDA_TG_SPLITK_S4=1
run_case tg_row4                tg FAIRY2I_CUDA_TG_ROW4=1
run_case tg_smem_code4          tg FAIRY2I_CUDA_TG_SMEM_CODE4=1
run_case tg_code4_prefetch      tg FAIRY2I_CUDA_TG_CODE4_PREFETCH=1
run_case tg_stage_interleave    tg FAIRY2I_CUDA_TG_STAGE_INTERLEAVE=1
run_case tg_l2_prefetch         tg FAIRY2I_CUDA_TG_L2_PREFETCH=1
