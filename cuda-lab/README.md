# Standalone Phase-Code CUDA Lab

This directory is an independent, from-scratch CUDA experiment inspired by the
Fairy2i phase-code idea. It does not copy the private collaboration kernel or
its GGUF/GGML plumbing.

It contains three binaries:

- `phase_gemv_lab`: operator microbenchmark across 12 kernel/tuning variants;
- `phase_runtime_lab`: multi-layer runtime prototype with persistent packed
  weights, workspace ownership, shape-aware dispatch, explicit streams, and
  CUDA Graph capture/replay versus eager execution.
- `phase_scheduler_lab`: shared-weight multi-request scheduler prototype with
  per-request buffers/streams/graphs, pinned-memory H2D/graph/D2H pipeline,
  sequential versus concurrent submission, and 1/2/4/8-request scaling.

## What It Implements

The lab evaluates two-stage phase quantization for a complex GEMV:

```text
y = U * x + W * conj(x)
```

Each complex coefficient is approximated by `q0 + q1`. Both stages use the
four-phase codebook:

```text
code 0: -real_scale    code 1: +real_scale
code 2: -imag_scale    code 3: +imag_scale
```

There is one real and one imaginary scale per `64 x 64` tile and per stream.
The four streams are `U.stage0`, `U.stage1`, `W.stage0`, and `W.stage1`.
Each stream packs 16 two-bit decisions into one `uint32_t`.

This is a reduced teaching/experiment model. The production project stores
additional scale metadata in FP16/signed ratio form and targets sparse int8
Tensor Cores; those production details are intentionally not reproduced here.

## Kernel Variants

| Variant | Mapping | Purpose | Registers / spill |
| --- | --- | --- | ---: |
| `row_scalar` | one thread per output row | Cost of lane-strided row walks | 39 / none |
| `warp_scalar` | one warp per row, coalesced 32-bit loads | Remove cross-lane stride and reduce with shuffles | 45 / none |
| `warp_vec4` | one warp per row, `uint4` per stream tile | 16-byte code loads and one scale lookup per 64 columns | 64 / none |
| `warp_row2` | one warp per two adjacent rows | Reuse activation and tile scales across two rows | 64 / none |
| `warp_row4` | one warp per four adjacent rows | Test whether more row reuse beats occupancy cost | 100 / none |
| `warp_row2_occ5` | row2 forced to >=5 blocks per SM | Test lower registers versus scheduling freedom | 46 / none |
| `warp_row2_ilp2` | two accumulator groups per row | Test a small ILP increase | 79 / none |
| `warp_row2_ilp4` | four stream-specific accumulators per row | Break FMA dependency chains | 80 / none |
| `warp_row2_ilp4o4` | ILP4 constrained to 64 registers | Test ILP at the original occupancy point | 64 / 44 B loads + stores |
| `warp_row2_ilp4x4` | ILP4 plus `float4` activation loads | Halve activation load instructions | 78 / none |
| `warp_row2_ilp4x4_sk2` | non-split kernel split over 2 K partitions + reduce | Test extra parallelism and partial-buffer cost | 73 + 14 / none |
| `warp_row2_ilp4x4_sk4` | non-split kernel split over 4 K partitions + reduce | Test the larger split/reduce overhead | 73 + 18 / none |

All twelve variants decode the same packed bytes and compute both real and
imaginary outputs. Input `x` is a full complex vector, so `W * conj(x)` is
actually exercised.

`warp_row2` and `warp_row4` group rows from the same 64-row tile, so the group
also shares all four stream scale pairs. The trade-off is register pressure:
the ILP variants trade more registers for independent accumulation chains,
while the constrained variants show what happens when occupancy is forced
without enough register budget.

## Correctness Protocol

The CUDA binary compares every output element against a double-precision CPU
reference that decodes the same packed streams independently. A variant passes
when `max_abs <= 1e-3` or the peak-normalized error is at most `2e-4`.

The CPU-only test also checks:

- the branchless formula used by the CUDA kernels against a direct complex
  multiply/reference formula;
- that the second residual stage lowers weight MSE relative to stage one;
- packed stream allocation and deterministic synthetic inputs.

## H20/sm90 Results

Environment: H20-24, GPU 2 (idle at experiment start), NVIDIA H20 `sm_90`,
driver `595.58.03`, CUDA Toolkit `13.2`, 78 SMs. All twelve variants passed the
double-precision CPU oracle on all shapes. The worst observed absolute error
was `9.01e-4`, and the worst peak-normalized error was `5.95e-6`.

Structural variants, median kernel time in milliseconds (warm-cache,
per-iteration CUDA events):

| Shape | Packed MiB | `row_scalar` | `warp_scalar` | `warp_vec4` | `warp_row2` | `warp_row4` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1024 x 1024` | 1.01 | 0.1002 | 0.0142 | 0.0147 | 0.0108 | 0.0152 |
| `4096 x 4096` | 16.12 | 0.3843 | 0.1251 | 0.1234 | 0.0778 | 0.0768 |
| `11008 x 4096` | 43.34 | 0.3884 | 0.3127 | 0.3088 | 0.1670 | 0.1852 |
| `16384 x 4096` | 64.50 | 0.4140 | 0.4660 | 0.4606 | 0.2549 | 0.2559 |

ILP / occupancy variants, same units:

| Shape | `warp_row2_occ5` | `warp_row2_ilp2` | `warp_row2_ilp4` | `warp_row2_ilp4o4` | `warp_row2_ilp4x4` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1024 x 1024` | 0.0109 | 0.0110 | 0.0105 | 0.0110 | **0.0101** |
| `4096 x 4096` | 0.0790 | 0.0785 | 0.0770 | 0.0798 | 0.0763 |
| `11008 x 4096` | 0.1710 | 0.1695 | 0.1653 | 0.1726 | **0.1650** |
| `16384 x 4096` | 0.2604 | 0.2580 | **0.2520** | 0.2623 | 0.2521 |

Split-K variants include both their main kernel and final reduce kernel:

| Shape | Non-split `ilp4x4` | `sk2` | `sk4` | Best variant | Best speedup vs `row_scalar` |
| --- | ---: | ---: | ---: | --- | ---: |
| `1024 x 1024` | **0.0101** | 0.0120 | 0.0165 | non-split | `9.91x` |
| `4096 x 4096` | 0.0763 | **0.0695** | 0.0700 | `sk2` | `5.53x` |
| `11008 x 4096` | **0.1650** | 0.1694 | 0.1704 | non-split | `2.35x` |
| `16384 x 4096` | 0.2521 | 0.2503 | **0.2493** | `sk4` | `1.66x` |

Raw logs are tracked in [`results/`](results/), including the exact host,
driver, CUDA version, verification errors, and min/p95/max timing spread.

### What the Data Shows

- On the small shape, coalescing alone gives `warp_scalar` a `7.07x` lead over
  `row_scalar`; row reuse plus ILP/vector tuning reaches `9.91x`.
- On the `64.5 MiB` shape, single-row warp kernels become slightly slower than
  `row_scalar`. With enough output rows, the baseline's warp-uniform activation
  accesses are broadcast through cache, so coalescing packed codes alone is not
  sufficient.
- `warp_row2` fixes the large-shape regression by loading each activation once
  for two rows and reusing tile scales. `warp_row4` adds reuse but loses
  occupancy and is slower on two shapes.
- `warp_row2_occ5` cuts registers to 46 with no spill but is slower everywhere.
  Register pressure is not the only limit; independent accumulation chains
  matter. `ilp4` splits the four streams into separate accumulators and wins,
  while forcing it back to 64 registers causes 44 bytes of spill traffic and
  regresses.
- `warp_row2_ilp4x4` adds 128-bit `float4` activation reads and halves those
  load instructions. With 78 registers and no spill, it is the best non-split
  kernel on three shapes and within 0.04% of `ilp4` on the fourth.
- Split-K 2/4 adds a partial buffer and a 14/18-register reduce kernel. It loses
  at `1024 x 1024` because launch/reduce overhead dominates, wins by about
  `9%` with `sk2` at `4096 x 4096`, loses at `11008 x 4096`, and edges ahead
  with `sk4` at `16384 x 4096`. An independent 500-iteration repeat on
  `4096 x 4096` measured `0.0697` (`sk2`) versus `0.0762 ms` (non-split).
- Shape-aware dispatch among non-split, `sk2`, and `sk4` reaches
  `104.5-275.4 GB/s` using logical packed-weight bytes over time and
  `1.66x-9.91x` over the row-per-thread baseline. This is not an HBM-bandwidth
  saturation claim.
- Nsight Compute is installed on H20, but hardware counters are blocked by the
  shared host (`ERR_NVGPUCTRPERM`). Timing and `ptxas` evidence are reported
  without inventing NCU metrics; Nsight Systems API/kernel-node summaries are
  tracked under `results/nsys-*`.

## Reproduce

CPU-only correctness gate (works without CUDA):

```bash
make -C cuda-lab cpu-test
```

Build and run one H20 shape:

```bash
export PATH=/usr/local/cuda/bin:$PATH
make -C cuda-lab CUDA_ARCH=90 phase_gemv_lab
CUDA_VISIBLE_DEVICES=1 ./cuda-lab/phase_gemv_lab \
    --m 4096 --k 4096 --warmup 20 --iters 200
```

Run the full shape sweep and save raw output (the script also auto-detects
`/usr/local/cuda/bin/nvcc` when `nvcc` is not on `PATH`):

```bash
CUDA_VISIBLE_DEVICES=1 ./cuda-lab/run_h20_experiments.sh cuda-lab/results
```

Build and run the multi-layer runtime lab directly:

```bash
make -C cuda-lab CUDA_ARCH=90 phase_runtime_lab
CUDA_VISIBLE_DEVICES=1 ./cuda-lab/phase_runtime_lab \
    --workload all --warmup 30 --iters 300
```

Run the concurrent request scheduler lab:

```bash
make -C cuda-lab CUDA_ARCH=90 phase_scheduler_lab
CUDA_VISIBLE_DEVICES=1 ./cuda-lab/phase_scheduler_lab \
    --max-requests 8 --warmup 10 --samples 30
```

### Runtime / System Layer

See [Runtime Layer](../docs/runtime-layer.md) for the full design and raw
results. Both graph and eager outputs matched exactly. On H20:

| Workload | Device kernels / eager host launches | Graph host launches | Eager median | Graph median | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `small8` (8 x `1024^2`) | 8 / 8 | 1 | 0.0582 ms | 0.0524 ms | `1.111x` |
| `square4` (4 x `4096^2`, `sk2`) | 8 / 8 | 1 | 0.2797 ms | 0.2746 ms | `1.019x` |

Graph capture runs after initialization, so timed replay contains only kernel
execution. One-time capture/instantiate cost is outside steady-state timing.
This is a runtime prototype, not a tokenizer, GGUF loader, or serving stack.

Nsight Systems 2025.6.3 validates the launch structure with node-level graph
tracing and a `cudaProfilerApi` capture range containing one eager plus one
graph forward. Both workloads show `cudaLaunchKernel = 8` and
`cudaGraphLaunch = 1`; `small8` records 16 GEMV node instances while `square4`
records 8 GEMV + 8 reduce node instances. Raw summaries are in `results/nsys-*`;
reproduce with `./profile_runtime_nsys.sh results`.

### Shared-Weight Request Scheduler

`phase_scheduler_lab` keeps one 8-layer `1024^2` packed model (8.06 MiB)
resident and allocates independent activation/partial buffers, a non-blocking
stream, and one 8-node CUDA Graph per request. All eight graph/eager outputs
matched exactly (`worst_max_abs = 0`).

| Requests | Sequential batch | Concurrent batch | Sequential req/s | Concurrent req/s | Batch speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0570 ms | 0.0569 ms | 17,546 | 17,566 | `1.001x` |
| 2 | 0.1087 ms | 0.0834 ms | 18,398 | 23,994 | `1.304x` |
| 4 | 0.2115 ms | 0.1298 ms | 18,911 | 30,827 | `1.630x` |
| 8 | 0.4173 ms | 0.2459 ms | 19,169 | 32,540 | `1.697x` |

Eight-request concurrency raises throughput by about `1.85x` over one request
and cuts batch latency by `1.697x` versus sequential graph submission. Gains
diminish after four requests as the GPU approaches compute/cache saturation.
Shared weights stay read-only; only per-request buffers and streams differ.

With pinned host input/output buffers, each request runs
`cudaMemcpyAsync(H2D) -> cudaGraphLaunch -> cudaMemcpyAsync(D2H)` on its own
stream. End-to-end batch includes both copies and sync:

| Requests | Sequential I/O batch | Concurrent I/O batch | Sequential req/s | Concurrent req/s | Batch speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0635 ms | 0.0624 ms | 15,758 | 16,024 | `1.017x` |
| 2 | 0.1360 ms | 0.0958 ms | 14,707 | 20,871 | `1.419x` |
| 4 | 0.2774 ms | 0.1415 ms | 14,418 | 28,269 | `1.961x` |
| 8 | 0.5307 ms | 0.2617 ms | 15,074 | 30,570 | `2.028x` |

At eight requests, concurrent I/O reaches about `94%` of the compute-only graph
throughput (`30.6k` vs `32.5k req/s`). Pinned memory plus per-request streams
allow copies and kernels to overlap; the sequential I/O batch pays about 27%
overhead over compute-only, while the concurrent pipeline pays about 6%.

The burst queue reuses the eight slots across 64 simultaneously arrived jobs
and times completion from batch arrival:

| Slots | Total 64-job time | Throughput | p50 latency | p95 latency | Speedup | Worst error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.0358 ms | 15,858 req/s | 2.0469 ms | 3.8871 ms | `1.000x` | 0 |
| 2 | 2.8233 ms | 22,668 req/s | 1.4384 ms | 2.6990 ms | `1.429x` | 0 |
| 4 | 2.0131 ms | 31,792 req/s | 1.0592 ms | 1.9496 ms | `2.005x` | 0 |
| 8 | 1.9082 ms | 33,539 req/s | 1.0117 ms | 1.8859 ms | `2.115x` | 0 |

Slot reuse with continuous event polling keeps all 64 outputs within zero error;
capacity 8 cuts burst p95 from `3.89` to `1.89 ms`, while most of the benefit
arrives by concurrency 4.

Open-loop fixed-arrival experiments inject 128 jobs continuously. At concurrency
8, the system remains stable across the load sweep; at 20k offered req/s, one
slot cannot keep up and the queue grows:

| Offered req/s | Achieved req/s | p50 | p95 | Max queue |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | 10,002 | 0.141 ms | 0.144 ms | 0 |
| 20,000 | 19,852 | 0.098 ms | 0.144 ms | 0 |
| 28,571 | 28,124 | 0.122 ms | 0.159 ms | 0 |
| 33,333 | 32,494 | 0.172 ms | 0.233 ms | 0 |

At 20k offered req/s, concurrency `1/2/4/8` achieves
`12.3k / 19.7k / 19.9k / 19.9k req/s`, with max queue depth
`64 / 2 / 0 / 0`. Two slots meet this load; extra streams do not raise offered
throughput once the arrival rate is matched.

The benchmark uses per-iteration CUDA events after warmup and reports median,
minimum, p95, and maximum kernel times. `GB/s` is the logical packed-weight
bytes divided by median time. It is a weight-read efficiency metric, not a
claim that all traffic reaches HBM; small shapes may reside in L2.

## Interpretation Boundaries

- This lab is a GEMV microbenchmark, not an end-to-end `llama.cpp` throughput
  result.
- `phase_runtime_lab` is a synthetic multi-layer runtime prototype. It
  demonstrates CUDA Graph and dispatch mechanics, not model-level token quality.
- `phase_scheduler_lab` is an in-process fixed-shape concurrency prototype, not
  a network request queue, paged-KV scheduler, or production serving engine.
- The RTX 4090 end-to-end project numbers and the H20 lab microbenchmark
  numbers answer different questions and must not be mixed.
- Logical packed bytes cover weights only. Activations and scales are tiny for
  the tested shapes, but the formula should still be treated as approximate.
- Shared H20 nodes can introduce preemption and bandwidth interference. Report
  the median plus spread and avoid ranking close variants from one sample.
- H20/sm90 results must remain separate from the historical RTX 4090 result.
