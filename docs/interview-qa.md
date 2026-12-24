# Interview Q&A

Use these as preparation prompts. The goal is to explain the mechanism and the
evidence, not to memorize word-for-word answers.

## 1. Why is the widely-linear transform lossless before quantization?

For a real matrix split into four blocks, define:

```text
U_r = 0.5(A11 + A22)    U_i = 0.5(A21 - A12)
W_r = 0.5(A11 - A22)    W_i = 0.5(A12 + A21)
```

With `x = x_r + i x_i`, the real and imaginary parts of
`y = Ux + W conj(x)` are:

```text
y_r = (U_r + W_r)x_r + (W_i - U_i)x_i
y_i = (U_i + W_i)x_r + (U_r - W_r)x_i
```

This exactly reconstructs the four real blocks of `A`. The loss happens only
when the complex coefficients are replaced by the phase codebook and scales.

## 2. Why use the codebook `{+1, -1, +i, -i}`?

Every real-expanded complex coefficient is represented by a phase plus a
magnitude scale. Restricting the phase to fourth roots of unity makes the
inner product expressible with integer sparse MMA after scale factoring:

- real-positive / real-negative values become one signed s8 channel,
- imaginary values become the orthographic signed s8 channel,
- each group of four real columns has a structured sparse form suitable for
  the `mma.sp` metadata path.

## 3. Why two residual stages?

Two-stage residual quantization approximates a complex coefficient as:

```text
w ~= q0 + q1
```

The first stage captures the dominant phase and magnitude; the second stage
quantizes the remaining residual. This improves the weight approximation at
the cost of additional code/scale tensors and extra MMA stages. The reference
implementation exposes the same idea in `quantize_two_stage`.

## 4. What does `tile64_v3` store?

For each linear layer, it stores four branch/stage combinations:

```text
U.s0, U.s1, W.s0, W.s1
```

Each contains packed 2-bit phase codes and scales. The fast path adds two
offline tensors:

- `codes4`: four code streams arranged for SPMMA fragment access
- `scale_params4`: per-tile base scales plus signed int8 scale ratios

The tensor names are resolved by the loader; a `codes4`-only model does not
need the older four separate code streams for execution.

## 5. Why pack weights offline?

Runtime packing adds:

- a first-forward preparation cost,
- a large temporary packed buffer,
- risk of reloading a second copy during model loading,
- a pack kernel inside CUDA Graph capture that gets replayed every decode step.

Offline packing moves that work to the GGUF conversion stage and keeps the
inference graph smaller.

## 6. What is the exact purpose of `codes4`?

The four U/W code matrices are stored in a layout that matches the sparse MMA
A-fragment consumer. The kernel can read the packed 32-bit words directly;
it does not have to gather and transpose four source code tensors on every
forward. The layout is a performance/data-representation optimization, not a
different mathematical quantization.

## 7. What does the sparse MMA instruction do?

The int8 path uses an instruction in the family:

```text
mma.sp.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32.satfinite
```

It computes a warp-level sparse matrix multiply with int8 operands and s32
accumulation. A metadata register describes which 2 of every 4 elements are
nonzero. The result is accumulated across K slices and scaled back to the
output dtype.

## 8. Why can `mma.sp` deadlock when `n_tokens` is padded?

The instruction is warp-synchronous. If lanes representing padding columns
return early, those lanes never arrive at the MMA while other lanes in the same
warp execute it. The fix is to keep every lane converged: inactive columns use
zero B fragments and zero scale, so they contribute nothing but still execute
the instruction.

## 9. How is the int8 result scaled back?

Activation values are converted to s8 with a tile scale. Weight values are
decoded from codes and per-tile scale parameters into s8 fragments. The SPMMA
instruction produces s32 partial sums. The stage-specific `base * int8_ratio`
factors and activation scales are applied when accumulating the float output.
The exact scale path is checked against the BF16 fallback oracle.

## 10. Why use BF16 fallback as the oracle?

The BF16 path shares model/graph semantics but avoids the int8 sparse packing
and MMA approximation. Comparing the optimized path to BF16 fallback isolates
the kernel/layout change from tokenizer, model-loading, and high-level graph
errors. The test covers aligned and non-aligned token counts.

## 11. Why split-K for decode?

Single-token decode has very little N-dimension parallelism. Split-K divides
the reduction dimension across warps and then reduces the partial results.
It increases parallelism at the cost of an extra compact/reduce phase.
For prefill, there is already enough token/layout parallelism, so split-K
often adds overhead rather than hiding it.

## 12. What is K3 prefill?

K3 reorganizes the multi-token prefill representation so the real,
U-imaginary, and W-imaginary contributions are handled across the K phase
while B fragments hold token groups. This gives the sparse MMA a cleaner
mapping for multiple tokens and allows token groups to share decoded work.
`gpb` controls how many token groups share A-side work in a block.

## 13. What is the difference between K3 and row4-pair?

They target different reuse dimensions:

- K3 focuses on multi-token/K-phase organization and token-group sharing.
- row4-pair explores sharing B-side work across four output blocks.

They are not independent proof that one switch is universally faster. The
correct default must be measured per GPU; on H20, forcing row4 was slower than
the default K3 path.

## 14. Why keep negative experiments?

Negative experiments define the search space:

- prefill K split-K regressed,
- higher occupancy attempts regressed,
- register/shared-memory prefetch variants regressed or were neutral,
- row4 was not universally beneficial across SM families.

They show that the final path was selected by measured trade-offs rather than
by adding every available optimization switch.

## 15. How did you handle CUDA Graph replay?

Packing a weight inside the captured graph turns a one-time preparation step
into a per-replay kernel. Offline codes4 removes the operation entirely.
When runtime packing still exists, the pack is kept on a side stream during
capture so the replay graph contains only inference work.

## 16. How did you verify cross-architecture behavior?

On H20/sm90, I rebuilt the CUDA extension for compute capability 9.0,
ran the sparse-transform and int8-prefill regression tests, and converted
public QAT weights into the same `tile64_v3` codes4 representation. The
deterministic CUDA output matched the official PyTorch QAT reference for the
tested prompt. This validates the execution path while keeping the historical
RTX 4090 benchmark separately labeled.

## 17. What can you not claim?

- I cannot claim the unavailable private 32B QAT weights were publicly
  reproduced.
- I cannot claim H20 reproduced the RTX 4090 throughput number.
- I cannot claim row4 alone caused the entire historical improvement.
- I cannot claim a fresh NCU trace unless one is exported and attached.

Stating boundaries clearly is part of the engineering result.

## 18. What did the standalone CUDA lab demonstrate?

It isolates two effects from the full `llama.cpp` integration:

1. **Coalescing**: one warp per row replaces lane-strided packed-code reads
   with contiguous reads and a shuffle reduction. At `1024 x 1024`, this was
   `7.07x` faster than one thread per row.
2. **Activation and scale reuse**: at `16384 x 4096`, the one-row warp was
   slightly slower than the naive kernel because the baseline's warp-uniform
   activation loads broadcast through cache. `warp_row2` makes one warp process
   two adjacent rows, so each activation load and each `64 x 64` tile scale is
   reused twice. That reduced median time from `0.4140 ms` to `0.2549 ms`.

The branchless decoder selects axis and sign, then applies two FMAs without
materializing dequantized weights. The tuning sequence is the useful part:

- `warp_row2` uses 64 registers and no spills;
- `warp_row2_occ5` cuts that to 46 registers but is slower on every shape,
  showing occupancy is not the sole bottleneck;
- `warp_row2_ilp4` gives each stream its own accumulator pair and breaks the FMA
  dependency chain with 80 registers;
- forcing ILP4 to 64 registers causes 44 bytes of spill loads/stores and
  regresses;
- `warp_row2_ilp4x4` uses 128-bit `float4` activation reads and lands at 78
  registers with no spills.

Split-K 2/4 adds another dispatch dimension. The main kernel writes partials
to a buffer and a 14/18-register reduce kernel sums them. Timing must include
both launches. `sk2` loses at `1024 x 1024`, wins about `9%` at `4096 x 4096`
(`0.0695` vs `0.0763 ms`, confirmed by a 500-iteration repeat at `0.0697` vs
`0.0762 ms`), loses at `11008 x 4096`, and `sk4` reaches `0.2493 ms` at
`16384 x 4096`.

Shape-aware dispatch among non-split, `sk2`, and `sk4` reaches
`0.0101 / 0.0695 / 0.1650 / 0.2493 ms` on the four shapes, or
`9.91x / 5.53x / 2.35x / 1.66x` over the row-per-thread baseline. All twelve
variants match the double-precision CPU oracle; worst absolute error is
`9.01e-4`.

## 19. What did the standalone runtime layer add?

It separates systems work from the operator microbenchmark:

1. **Lifetime and layout**: pack codes/scales on the host, upload once, and
   keep per-layer input/output/partial buffers resident.
2. **Planner**: choose non-split, `sk2`, or `sk4` from the layer's `M`
   dimension using measured H20 regimes.
3. **Launch plumbing**: explicit non-blocking stream. All kernel launches take
   a stream argument, so the same code runs eagerly or inside a graph.
4. **CUDA Graph**: capture only steady-state kernels, instantiate once, then
   replay the whole multi-layer forward with one host API call. Input and
   output buffers are pointer-stable; no allocation or copy happens in capture.

On H20, `small8` (8 layers of `1024^2`) had 8 device kernels and 8 eager host
launches; graph replay used 1 host launch and measured `0.0582 -> 0.0524 ms`
(`1.111x` event, `1.108x` sustained wall time). `square4` (4 layers of
`4096^2`, each using `sk2`, so 8 kernels) measured `0.2797 -> 0.2746 ms`
(`1.019x` event, `1.022x` wall time). Graph and eager outputs were exactly
equal (`max_abs = 0`).

Nsight Systems node-level profiling confirms the API structure: both capture
ranges contain 8 `cudaLaunchKernel` calls and 1 `cudaGraphLaunch`. Kernel node
counts are unchanged by the graph: small8 records 16 GEMV instances across one
eager and one graph forward; square4 records 8 GEMV + 8 reduce node instances.
This separates launch-count reduction from arithmetic reduction.

The larger gain on `small8` is expected: short kernels make host launch gaps a
larger fraction of the timeline. A graph does not reduce kernel compute or
memory traffic; it reduces dispatch overhead and makes graph structure
explicit.

## 20. What did the concurrent request scheduler demonstrate?

The scheduler lab shares one 8-layer `1024^2` model (8.06 MiB packed weights)
read-only across up to eight requests. Each request owns independent
activation/partial buffers (3.00 MiB total for eight), one non-blocking stream,
and one 8-node CUDA Graph. All eight requests matched eager output exactly
(`worst_max_abs = 0`).

Sequential graph submission uses one stream and gets about `19.2k req/s` at
eight requests. Launching each request graph on its own stream raises
throughput to `32.5k req/s` and reduces batch time from `0.4173` to
`0.2459 ms` (`1.697x`). For 1/2/4/8 requests the concurrent batch is about
`1.001x / 1.304x / 1.630x / 1.697x` versus sequential submission: gains flatten
after four.

The explanation is resource utilization, not magic concurrency. A `1024^2`
layer's grid is too small to fill all 78 SMs alone, so interleaving independent
requests fills idle SMs. Once enough request work is in flight, shared compute
and cache bandwidth become the limit and extra streams stop scaling linearly.
This is why a scheduler needs measured concurrency limits rather than assuming
more streams are always faster.

The pinned-I/O experiment makes the scheduler realistic. Each request has
pinned host input/output buffers and queues `cudaMemcpyAsync(H2D) ->
cudaGraphLaunch -> cudaMemcpyAsync(D2H)` on its stream. At eight requests,
sequential I/O takes `0.5307 ms`, concurrent I/O takes `0.2617 ms`
(`2.028x`), and sustained throughput is `30.6k req/s`. That is about `94%` of
compute-only throughput (`32.5k req/s`): the concurrent pipeline adds ~6%
overhead versus ~27% for the sequential I/O queue. Pinned host memory allows
real asynchronous copies, and independent streams overlap one request's copies
with another request's kernels. All pinned-I/O outputs matched eager exactly.

The 64-job burst queue makes the trade-off concrete. All jobs arrive at once
and reuse 1/2/4/8 bounded slots. Completion events are polled before a slot
reuses its pinned buffers and graph; latency is arrival-to-D2H completion.
Throughput is `15.9k / 22.7k / 31.8k / 33.5k req/s`, and p95 latency is
`3.89 / 2.70 / 1.95 / 1.89 ms`. Four slots capture most throughput; eight
mainly reduce the tail. All 64 outputs matched eager exactly. Under continuous
open-loop arrivals, the capacity boundary is visible directly: at 20k offered
req/s, one slot achieves `12.3k req/s` and queue depth 64 (p95 `3.99 ms`), two
slots achieve `19.7k` with queue depth 2 (p95 `0.184 ms`), and four/eight slots
remove the queue (p95 ~`0.143 ms`). A concurrency-8 load sweep from 10k to
33.3k offered req/s remains stable, with p95 rising from `0.144` to `0.233 ms`.
This is still a finite in-process fixed-arrival simulation, not a network SLA.

## 21. What would you do next?

1. Export NCU hardware-counter metrics for the main kernels once the host grants
   performance-counter permission (`ERR_NVGPUCTRPERM` blocked the NCU attempt;
   Nsight Systems API/kernel timelines are already available).
2. Re-tune K3/row4/cache dispatch per SM architecture.
3. Investigate L2/scoreboard latency and code4 working-set access.
4. Fuse quant/reduce stages where kernel-launch overhead is material.
5. Add a public CI target that compiles the CUDA extension and runs the
   correctness suite on a GPU runner.
