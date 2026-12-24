# Engineering Notes and Negative Results

## Debugging Stories

### 1. Warp deadlock on non-aligned token counts

The int8 prefill SPMMA path originally let lanes with padded token columns
return early. Those lanes skipped `mma.sp`, while other lanes in the same warp
still executed it. Because `mma.sp` is warp-synchronous, small and
non-aligned batches could hang the GPU.

Fix:

- all 32 lanes always execute the MMA,
- inactive token columns use zero B fragments and zero scales,
- regression coverage includes `n_tokens = 1, 3, 7, 63, 65`.

### 2. Duplicate weight loading and runtime pack regression

The offline codes4 experiment initially caused a second loading path for packed
weights. Memory roughly doubled and decode throughput collapsed. The corrected
loader:

- recognizes the pre-packed metadata,
- avoids loading a redundant runtime copy,
- skips the runtime pack kernel when `codes4` is present,
- reuses the packed weights across CUDA Graph replay.

The original weekly report estimated about `7.45 GiB` for the eliminated
first-forward runtime pack.

### 3. CUDA Graph playbook

Packing inside a captured CUDA Graph would be replayed on every generation
step. Moving the pack to an offline artifact or a side stream during capture
keeps the graph's hot path limited to decoder kernels and reduction.

## Rejected or Context-Dependent Optimizations

These are useful signals: a strong portfolio should show what did not work and
why.

| Idea | Observed direction | Disposition |
| --- | --- | --- |
| Prefill K-dimension split-K | Slower in tested prefill shapes | Rejected |
| Two warps per block for occupancy | Small negative drift | Rejected |
| uint4 group load plus shuffle broadcast | Large negative drift | Rejected |
| Decode row4 / shared-memory code4 / L2 prefetch variants | Negative or neutral | Kept behind explicit switches |
| Row4-pair on H20 | Slower than default K3 path | Hardware-sensitive; not a universal default |
| Offline `scale_params4` slim model | No decode gain | Experimental only |

The transferable lesson is to separate **correctness invariants** from
**hardware-specific performance defaults**. A kernel strategy that is optimal
on one SM family can regress on another.

## Standalone Experiment: Coalescing Alone Was Not Enough

The self-contained CUDA lab reproduced the same lesson with a controlled
phase-code GEMV workload:

1. `row_scalar` assigns one thread per output row. At `1024 x 1024` it is slow
   because only 1024 threads exist and each warp walks rows at a large stride.
2. `warp_scalar` assigns one warp per row and coalesces packed code reads. It
   is `7.07x` faster at `1024 x 1024`.
3. At `16384 x 4096` (`64.5 MiB` packed weights), `warp_scalar` becomes
   slightly *slower* than `row_scalar` (`0.4660` vs `0.4140 ms`). The baseline
   has enough threads to hide latency, and its warp-uniform activation reads
   broadcast efficiently through cache. Coalescing weights alone is not
   sufficient.
4. `warp_row2` lets one warp process two adjacent rows. Both rows share each
   activation read and the same `64 x 64` tile scales. It reduces the large
   shape to `0.2549 ms`, `1.62x` faster than the baseline and `1.83x` faster
   than `warp_scalar`.
5. `warp_row4` adds more reuse but raises register use from 64 to 100. It is
   neutral at large shapes and slower on two shapes.
6. Occupancy alone is not the answer: forcing row2 to at least five resident
   blocks cuts registers from 64 to 46 without spilling, yet is slower on all
   four shapes. Splitting each row into four stream-specific accumulators
   exposes independent FMA chains and wins; two accumulator groups do not.
7. Forcing ILP4 back to 64 registers produces 44 bytes of spill loads/stores
   and regresses. Adding 128-bit `float4` activation loads instead gives
   `warp_row2_ilp4x4` at 78 registers with no spill.
8. Split-K 2/4 adds a partial buffer and a 14/18-register reduce kernel. It is
   slower at `1024 x 1024` (`0.0120/0.0165` vs `0.0101 ms`) because launch and
   reduction overhead dominate, but `sk2` wins about `9%` at `4096 x 4096`
   (`0.0695` vs `0.0763 ms`) and `sk4` edges ahead at `16384 x 4096` (`0.2493`
   vs `0.2521 ms`). It loses at `11008 x 4096`.
9. A shape-aware dispatch among non-split, `sk2`, and `sk4` reaches
   `0.0101 / 0.0695 / 0.1650 / 0.2493 ms`, or
   `9.91x / 5.53x / 2.35x / 1.66x` over the row-per-thread baseline.

This experiment shows why optimization needs a measured roofline and a
negative result: vectorizing the obvious packed-weight load was less important
than reusing activations and scales, then exposing enough ILP without
spilling, and finally making split-K a shape-dependent choice instead of a
universal default.

### System experiment: eager launch loop versus CUDA Graph

The runtime lab keeps every layer's packed weights and activation buffers
resident. The planner selects non-split for `1024^2` layers and `sk2` for
`4096^2` layers. The graph captures only kernel nodes after setup, so one
`cudaGraphLaunch` replaces the eager host loop:

| Workload | Eager launch count | Graph launch count | Eager median | Graph median | Event speedup | Wall speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `small8` | 8 | 1 | 0.0582 ms | 0.0524 ms | `1.111x` | `1.108x` |
| `square4` | 8 | 1 | 0.2797 ms | 0.2746 ms | `1.019x` | `1.022x` |

Both workloads passed exact graph-versus-eager comparison. The small stack
gains more because each layer is short and launch gaps are a large fraction of
the timeline. This shows why CUDA Graph belongs in a runtime layer, while
shape-aware operator selection belongs in the dispatcher.

Nsight Systems node-level tracing confirms the mechanism without relying only
on wall time: the capture range records 8 `cudaLaunchKernel` calls and 1
`cudaGraphLaunch` for each workload. GPU node counts show Graph replay does not
remove arithmetic: `small8` contains 16 GEMV node instances across one eager
and one graph forward; `square4` contains 8 GEMV + 8 reduce nodes. The graph
moves dispatch overhead, not kernel execution. NCU counters remain blocked by
`ERR_NVGPUCTRPERM`, so no SM/DRAM/L2 counter claims are made.

### System experiment: shared-weight multi-request concurrency

The scheduler lab keeps one 8-layer `1024^2` model resident and gives each
request private activation buffers, a non-blocking stream, and an 8-node Graph.
All eight requests matched eager output exactly.

| Requests | Sequential batch | Concurrent batch | Sequential req/s | Concurrent req/s | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0570 ms | 0.0569 ms | 17,546 | 17,566 | `1.001x` |
| 2 | 0.1087 ms | 0.0834 ms | 18,398 | 23,994 | `1.304x` |
| 4 | 0.2115 ms | 0.1298 ms | 18,911 | 30,827 | `1.630x` |
| 8 | 0.4173 ms | 0.2459 ms | 19,169 | 32,540 | `1.697x` |

A single short-layer request does not fill all 78 SMs. Running independent
graphs on separate streams raises throughput about `1.85x` over one request.
The gain flattens after four requests: more streams do not scale linearly once
compute and cache shared by the SM become the limit. The system signal is the
whole curve, not just the best number.

Adding pinned host buffers and async H2D/D2H turns each request stream into a
small pipeline: copy input, replay graph, copy output. At eight requests:

| Requests | Sequential I/O batch | Concurrent I/O batch | Concurrent req/s | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0635 ms | 0.0624 ms | 16,024 | `1.017x` |
| 2 | 0.1360 ms | 0.0958 ms | 20,871 | `1.419x` |
| 4 | 0.2774 ms | 0.1415 ms | 28,269 | `1.961x` |
| 8 | 0.5307 ms | 0.2617 ms | 30,570 | `2.028x` |

The eight-request pipeline retains about `94%` of compute-only graph throughput.
Its overhead over compute-only is about 6%, versus 27% for the sequential I/O
queue. Pinned memory is the enabling mechanism: pageable host copies cannot be
overlapped as reliably, and per-request streams let one request's D2H or H2D
overlap another request's kernels. Pinned-I/O outputs matched eager exactly.

The burst queue then removes the ideal-batch assumption: 64 jobs arrive at once
and share a bounded pool of 1/2/4/8 slots. Event polling detects slot completion
before reusing pinned buffers and graphs:

| Slots | 64-job total | Throughput | p50 latency | p95 latency | Speedup | Worst error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.0358 ms | 15,858 req/s | 2.0469 ms | 3.8871 ms | `1.000x` | 0 |
| 2 | 2.8233 ms | 22,668 req/s | 1.4384 ms | 2.6990 ms | `1.429x` | 0 |
| 4 | 2.0131 ms | 31,792 req/s | 1.0592 ms | 1.9496 ms | `2.005x` | 0 |
| 8 | 1.9082 ms | 33,539 req/s | 1.0117 ms | 1.8859 ms | `2.115x` | 0 |

Eight slots cut p95 from `3.89` to `1.89 ms` and improve throughput `2.12x`,
but four slots already capture most of the gain. The remaining improvement is
tail reduction, not linear scaling. All 64 reused-slot outputs matched eager
exactly.

Finally, the open-loop mode injects 128 jobs at fixed inter-arrival times. At
concurrency 8, offered loads `10k / 20k / 28.6k / 33.3k req/s` are tracked at
`10.0k / 19.9k / 28.1k / 32.5k req/s`, with max queue depth zero and p95
latency `0.144 / 0.144 / 0.159 / 0.233 ms`. At 20k offered req/s, one slot
saturates at `12.3k req/s` and grows a queue of 64; two slots achieve `19.7k`
with max queue 2, and four/eight slots remove the queue. This identifies the
capacity boundary directly instead of assuming more streams always help.
