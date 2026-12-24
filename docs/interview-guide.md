# Interview Guide

## Three-Minute Project Pitch

1. **Problem**: Fairy2i replaces regular real linear layers with a
   widely-linear complex form `y = Ux + W conj(x)` and quantizes weights toward
   `{+1, -1, +i, -i}`. The goal was to make this run efficiently on NVIDIA
   CUDA instead of paying for a slow dequantize-then-dense path.
2. **Data layout**: The `tile64_v3` model stores codes and tile scales. For the
   fast path, four code streams are packed offline into a `codes4` SPMMA layout
   and tile scales into `scale_params4`, so the kernel no longer packs weights
   at the first forward or during CUDA Graph replay.
3. **Kernel paths**: Decode uses split-K, compact intermediates, and a final
   reduce. Prefill uses K3 SPMMA multi-token layouts and token-group reuse, with
   row4-pair and cache/layout variants explored by A/B testing.
4. **Verification**: Int8 SPMMA is compared against the BF16 fallback over
   aligned and non-aligned token counts. The important correctness edge case is
   keeping all lanes convergent around `mma.sp`.
5. **Results and boundaries**: My RTX 4090 optimization in the original private
   collaboration improved `pp512` from about 1200-1300 to `1937.86 +/- 26.12 t/s` (about
   `+60%`) while `tg256` was `79.17 +/- 0.11 t/s`. On H20/sm90, I verified the
   build, regression suite, and real public QAT surrogate; performance is
   hardware-sensitive and not a like-for-like replacement for the 4090 run.
6. **Independent CUDA lab**: I also built a from-scratch phase-code GEMV lab to
   isolate kernel trade-offs. After A/B tests across coalescing, row reuse,
   occupancy, ILP, spills, vector loads, and split-K/reduce, shape-aware
   dispatch was `1.66x-9.91x` faster than a row-per-thread baseline over four
   working-set sizes, with every output checked against a double-precision CPU
   decoder.
7. **Runtime layer**: around those kernels I added persistent weights,
   workspace ownership, shape-aware dispatch, explicit stream plumbing, and
   CUDA Graph capture/replay. On H20, 8 eager host launches collapsed to 1 and
   cut event time by `1.111x` on a launch-bound 8-layer stack and `1.019x` on a
   4-layer `4096^2` split-K stack, with exact graph/eager output equality.
   Nsight Systems node-level tracing confirms 8 explicit `cudaLaunchKernel`
   calls versus 1 `cudaGraphLaunch`.
8. **Concurrent scheduler**: one packed model is shared read-only across up to
   eight requests, each owning private buffers, a stream, and an 8-node graph.
   At eight requests, concurrent submission improved batch time `1.697x` over
   sequential submission and throughput from `19.2k` to `32.5k req/s`, with
   exact per-request output agreement. A pinned-memory `H2D -> Graph -> D2H`
   pipeline reaches `30.6k req/s` end-to-end (`2.028x` over sequential I/O),
   retaining about `94%` of compute-only throughput. Open-loop sweeps identify
   the capacity boundary and queue buildup rather than assuming linear scaling.

## Whiteboard Questions to Master

- Derive the block decomposition of `A` into `U` and `W` and prove
  `y = Ux + W conj(x)` is equivalent before quantization.
- Explain why `codes4` contains four streams and what changes between
  `codes`, `scales`, `codes4`, and `scale_params4`.
- Explain the difference between `LLAMA_ROPE_TYPE_NORM` and
  `LLAMA_ROPE_TYPE_NEOX`, and why a Hugging Face checkpoint's Q/K layout matters
  during conversion.
- Trace one int8 SPMMA call from BF16 activations to s8 fragments, scale
  application, `mma.sp.m16n8k64`, accumulator, and output conversion.
- Explain why a lane cannot early-return before `mma.sp`, and how zero
  fragments preserve correctness for padded tokens.
- Compare split-K decode with K3 prefill: parallelism, reduction cost, memory
  traffic, and occupancy trade-offs.
- Explain CUDA Graph capture constraints and why packing must be outside the
  graph or handled by a side stream.
- Derive the branchless phase-code decode and explain why `warp_row2` reuses
  both activations and tile scales.
- Explain why `occ5` (46 regs) loses, why ILP4 (80 regs) wins, and why forcing
  ILP4 to 64 registers spills and regresses.
- Explain why split-K is not universally good: launch/reduce cost dominates at
  small shapes, while wave parallelism helps at `4096 x 4096` and
  `16384 x 4096`.
- Explain what can be captured in a CUDA Graph, why allocation/copy belong
  outside capture, and why stable buffers make multi-layer replay possible.
- Explain how shared read-only weights, per-request buffers, and per-request
  streams preserve isolation while allowing concurrent graph execution.
- Explain why pinned host memory matters for `cudaMemcpyAsync`, and how
  per-request streams overlap H2D/D2H with other requests' kernels.
- Explain the difference between ideal batch throughput and a 64-job burst with
  bounded slots, event polling, queue wait, and p95 tail latency.

## Six Stories to Prepare

### Story A: The non-aligned token deadlock

- **Symptom**: small / irregular token counts could hang the GPU.
- **Root cause**: padded lanes returned early and skipped warp-synchronous
  `mma.sp`.
- **Fix**: all lanes execute with zero B fragments and zero scale for inactive
  columns.
- **Evidence**: regression cases `1, 3, 7, 63, 65` pass against BF16 fallback.

### Story B: Offline codes4 and memory regression

- **Symptom**: a packed copy was loaded twice, memory doubled, and decode
  throughput collapsed.
- **Root cause**: runtime pack and offline pack paths overlapped.
- **Fix**: loader recognizes pre-packed artifacts, skips redundant copies and
  packing, and bypasses pack work during graph replay.
- **Evidence**: first-forward runtime pack was removed; documented estimate
  about `7.45 GiB`.

### Story C: Hardware-sensitive tuning

- **Observation**: strategies that helped or were neutral on RTX 4090 did not
  automatically win on H20.
- **Example**: forcing row4 on H20 was slower than the default K3 path.
- **Lesson**: keep correctness invariants shared, but make dispatch and
  defaults architecture-dependent and evidence-driven.

### Story D: Coalescing alone lost at the largest shape

- **Experiment**: a standalone phase-code complex GEMV compared row-per-thread,
  one-row-per-warp, vector-load, row2, and row4 kernels on H20.
- **Observation**: one-row-per-warp was `7.07x` faster at `1024 x 1024`, but
  slightly slower than the naive kernel at `16384 x 4096` (`0.4660` vs
  `0.4140 ms`).
- **Diagnosis**: at large row count the naive kernel has ample threads and its
  warp-uniform activation accesses broadcast through cache. Coalescing packed
  code reads does not fix repeated activation/scale work.
- **Fix**: `warp_row2` processes two rows per warp, loads each activation once,
  and reuses the same `64 x 64` tile scales. It reaches `0.2549 ms` at the
  large shape. `warp_row2_ilp4x4` splits four stream accumulators and halves
  activation load instructions with `float4`, reaching `0.2521 ms` at 78
  registers with no spill.
- **Rejected follow-ups**: row4 uses 100 registers and is not consistently
  faster; forcing row2 to 46 registers lowers occupancy pressure but slows all
  shapes; forcing ILP4 to 64 registers spills 44 bytes and regresses.
- **Follow-up**: split-K 2/4 loses at `1024 x 1024` due launch/reduce overhead,
  wins about `9%` with `sk2` at `4096 x 4096`, loses at `11008 x 4096`, and
  `sk4` edges ahead at `16384 x 4096`. The best dispatch is shape-dependent.
- **Evidence**: all twelve variants match the CPU oracle with worst absolute
  error `9.01e-4`; raw logs are in `cuda-lab/results/`.

### Story E: From kernels to a runtime

- **Design**: the runtime selects a kernel by shape, owns persistent packed
  weights and activation buffers, and captures the steady-state multi-layer
  chain after setup.
- **Observation**: `small8` (8 layers x `1024^2`) recorded 8 device kernels and
  8 eager host launches; graph replay used 1 host launch and reduced event
  median from `0.0582` to `0.0524 ms` (`1.111x`). `square4` (4 x `4096^2`, each
  `sk2` = 2 kernels) went from `0.2797` to `0.2746 ms` (`1.019x`).
- **Profiler evidence**: Nsight Systems node-level tracing records 8
  `cudaLaunchKernel` + 1 `cudaGraphLaunch` in both capture ranges, with 16 GEMV
  node instances for small8 and 8 GEMV + 8 reduce nodes for square4.
- **Correctness**: graph and eager outputs matched exactly (`max_abs = 0`) on
  both workloads.
- **Lesson**: graph capture removes host dispatch overhead, not kernel work;
  its relative benefit shrinks when kernels are long. Runtime dispatch and
  graph structure must be designed together.

### Story F: Request concurrency and diminishing returns

- **Design**: one 8-layer packed model is shared read-only. Each request has
  private activation/partial buffers, its own non-blocking stream, and one
  8-node CUDA Graph.
- **Observation**: eight requests on one sequential stream reach about
  `19.2k req/s`; concurrent request graphs reach `32.5k req/s` and reduce batch
  latency from `0.4173` to `0.2459 ms` (`1.697x`).
- **Scaling**: 1/2/4/8 request batch speedups over sequential submission are
  `1.001x / 1.304x / 1.630x / 1.697x`. Gains flatten after four requests.
- **Diagnosis**: short `1024^2` kernels leave SMs underfilled with one request;
  more streams improve utilization until shared compute/cache saturates.
- **Correctness**: all eight graph outputs matched eager (`max_abs = 0`), and
  only request buffers are duplicated; weights remain a single 8.06 MiB copy.
- **Pinned I/O pipeline**: each request runs async `H2D -> Graph -> D2H` on its
  stream using pinned host buffers. Eight-request batch time drops from
  `0.5307` (sequential I/O queue) to `0.2617 ms` (`2.028x`), sustaining
  `30.6k req/s`. Overhead over compute-only is ~6% concurrent versus ~27%
  sequential, and all pinned-I/O outputs matched eager exactly.
- **Burst queue**: 64 simultaneously arrived jobs reuse 1/2/4/8 slots with
  completion-event polling. Throughput is `15.9k / 22.7k / 31.8k / 33.5k req/s`
  and p95 queue latency falls from `3.89` to `1.89 ms`. Four slots capture most
  throughput; eight mainly tighten the tail. All 64 outputs had zero error.
- **Open-loop capacity**: at 128 jobs and 20k offered req/s, one slot saturates
  at `12.3k req/s`, queue depth 64, p95 `3.99 ms`; two slots reach `19.7k`,
  queue depth 2, p95 `0.184 ms`; four/eight remove the queue. At concurrency
  8, loads from 10k to 33.3k stay stable with p95 `0.144-0.233 ms`.

## Questions You Should Expect

1. Why use sparse Tensor Cores for a 2-bit codebook? Where does the 2:4
   sparsity come from after real expansion?
2. Why store `base` plus signed int8 ratios for scale parameters? What error
   does this introduce?
3. What is the difference between the BF16 fallback and the int8 SPMMA path?
   Which one is the numerical oracle?
4. How do you distinguish a memory-bound kernel from a compute-bound kernel
   with NCU/NSYS metrics?
5. Why can split-K hurt prefill even if it helps decode?
6. How would you make this model's inference robust on a new SM architecture?
7. Why does `warp_row2` beat both `row_scalar` and `warp_scalar` on different
   shape regimes, and why do occupancy-only and row4 not dominate it?
8. Why does split-K help at `4096 x 4096` but hurt at `11008 x 4096`, and what
   must be included when timing it?
9. Why can graph capture not include a `cudaMalloc` or `cudaMemcpy`, and why
   does a multi-layer graph need pointer-stable activation buffers?
10. Why do more concurrent requests stop increasing throughput, and how would
    you distinguish SM underfill from cache/compute saturation?
11. Why use pinned host memory with `cudaMemcpyAsync`, and what synchronization
    is required for `H2D -> Graph -> D2H` on each request stream?
12. Why can bounded-slot throughput and p95 improve together for a finite burst,
    and what would change under continuous open-loop arrivals?

## Honest Boundaries

- Do not claim the original 32B QAT output quality if the private weights are
  unavailable. The public QAT 7B model validates the implementation path, not
  the private 32B artifact.
- Do not claim `row4` alone caused the full 60% improvement; describe it as one
  of several layout/A-B experiments.
- Do not invent a raw NCU counter trace. Nsight Systems API/kernel node
  timelines are available, but NCU SM/DRAM/L2 counters were blocked; state the
  distinction explicitly.
- The private collaboration history contains `Co-authored-by: Cursor`. Be
  transparent about AI coding assistance, and be ready to explain the code and
  experiments without relying on generated text.
- The CUDA lab is a synthetic GEMV microbenchmark. Its speedups are relative to
  the lab's own row-per-thread baseline and are not end-to-end model numbers.
- Nsight Compute hardware counters were blocked by `ERR_NVGPUCTRPERM` on the
  shared H20 node; do not claim NCU evidence from the lab. Nsight Systems API and
  kernel node counts are available, along with timing and `ptxas` evidence.
- The runtime is a synthetic multi-layer prototype. Do not claim it includes a
  tokenizer, GGUF loader, KV cache, or serving scheduler.
- The scheduler is an in-process fixed-shape prototype. It has no network
  admission queue, paged KV cache, or production request lifecycle.
- Burst p95 and open-loop p95 are finite in-process schedules. They are not
  network-generated or production SLA results.
