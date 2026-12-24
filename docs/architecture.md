# Architecture

## 1. Widely-Linear Complex Layer

A real linear matrix `A` with even dimensions is split into four blocks:

```text
A = [ A11  A12 ]
    [ A21  A22 ]
```

The equivalent widely-linear complex layer is:

```text
y = U * x + W * conj(x)
```

where:

```text
U_real = 0.5 * (A11 + A22)
U_imag = 0.5 * (A21 - A12)
W_real = 0.5 * (A11 - A22)
W_imag = 0.5 * (A12 + A21)
```

Before quantization this representation is algebraically equivalent to the
original real matrix. Each complex coefficient is then quantized toward the
fourth-root-of-unity codebook `{+1, -1, +i, -i}` with per-tile scales. Two
recursive residual stages improve the approximation:

```text
W_q = stage0 + stage1
```

The standalone reference in [widely_linear.py](../reference/widely_linear.py)
implements the transform and checks the equivalence with the real block matrix.

## 2. GGUF Representation

For each quantized linear layer, the `tile64_v3` representation stores four
branch/stage pairs:

```text
U.s0, U.s1, W.s0, W.s1
```

Each pair contains:

- `codes`: packed 2-bit phase decisions, stored as `I8`
- `scales`: real/imaginary tile scales, stored as `F16`

The CUDA fast path additionally consumes offline pre-packed tensors:

- `codes4`: four code streams arranged for the SPMMA A-fragment access pattern
- `scale_params4`: per-tile base scales plus signed int8 scale ratios

The offline path avoids allocating and rebuilding a runtime packed copy during
model execution. This is especially important for CUDA Graph capture and
replay, where a pack operation inside the captured graph would otherwise be
replayed on every decode step.

## 3. Sparse Tensor Core Path

The int8 path uses:

```text
mma.sp.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32.satfinite
```

Inputs are quantized from BF16 activations into s8 fragments and scales.
Weight codes are decoded through compact LUTs into s8 sparse values and
2:4-sparse metadata. The accumulator is scaled back to the output dtype after
the SPMMA stages.

Key invariants:

- All lanes in a warp execute `mma.sp`, including inactive/padded token
  columns; padded columns contribute zero fragments.
- `n_tokens` does not need to be a multiple of 8, but tail tiles must keep the
  warp converged.
- The int8 path is compared against the BF16 fallback as a numerical oracle.

## 4. Prefill and Decode Paths

Decode (`n_tokens` small):

- warp-level split-K
- compact intermediate accumulation
- final reduce to the destination tensor
- pair split-K for small batches
- optional S4 exploration path (8 warps x 4 slices)

Prefill (`n_tokens > 8`):

- K3 SPMMA is the default path
- multiple token groups share A-side decoded fragments
- `gpb = 4` groups per block is the documented default
- row4-pair and cache/layout variants are explored through explicit dispatch
  or environment switches

The dispatch is hardware-sensitive. A strategy that wins on one GPU family
must be rechecked on another architecture before becoming a default.

## 5. CUDA Graph Interaction

Runtime packing cannot safely sit inside a captured graph path. The optimized
implementation supports offline `codes4` and a graph pack bypass that uses a
side stream during capture. On graph replay, the pre-packed weights are reused
instead of issuing another packing pass.

## 6. Profiling Questions

Useful measurements for this project:

- `wlinear` vs attention vs elementwise kernel share (NSYS)
- kernel duration, SM throughput, DRAM throughput, warp active, and L2 behavior
  (NCU)
- cold vs warmed-up `pp512` and `tg256`
- same-GPU, same-thermal A/B comparisons with multiple repeats
- regression boundary: fixed-seed outputs, maximum absolute error versus BF16
  fallback, and non-aligned token counts

## 7. Standalone Runtime Prototype

The personal portfolio also contains a small runtime around the from-scratch
GEMV kernels. It keeps packed codes and scales resident per layer, allocates
stable input/output/partial buffers, dispatches by measured `M`-dimension
regimes, and submits work on an explicit non-blocking stream. After
initialization it captures the multi-layer forward once and replays it as one
CUDA Graph launch.

This separates systems concerns from kernel concerns: the planner chooses the
operator path, the runtime owns lifetime and launch scheduling, and graph
equivalence is checked against eager execution on the same buffers. Details and
raw results are in [runtime-layer.md](runtime-layer.md).

A second prototype, `phase_scheduler_lab`, keeps one model's weights shared
across up to eight requests. Each request owns private activation/partial
buffers, a non-blocking stream, and a CUDA Graph. Launching request graphs on
separate streams fills idle SMs and raises eight-request throughput from about
`19.2k` sequential to `32.5k req/s` concurrent, with exact output agreement.
With pinned host buffers and async H2D/D2H on each request stream, the
end-to-end eight-request batch is `2.028x` faster than the sequential I/O
queue and sustains `30.6k req/s`, about `94%` of compute-only throughput. A
64-job burst queue reuses slots with event completion polling; eight slots cut
p95 queue latency from `3.89` to `1.89 ms` at `33.5k req/s`, with zero error.
Under a 128-job open-loop 20k req/s arrival schedule, one slot saturates at
`12.3k req/s` with queue depth 64, while two slots track the offered load at
`19.7k req/s`.
