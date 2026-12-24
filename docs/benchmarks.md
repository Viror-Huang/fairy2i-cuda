# Benchmarks and Verification

## Historical RTX 4090 Result

Source: my optimization work and weekly report during the original private
collaboration. These RTX 4090 results are historical and were not rerun on H20
or in this standalone repository.

- GPU: NVIDIA GeForce RTX 4090
- Model: `FairyDS1-32B-2bit-math.tile64_v3.bf16-normal.codes4.gguf`
- Model footprint: about 17 GB
- Launch: `-ngl 999`, warmed up on the same GPU
- Starting point: `pp512` about 1200-1300 t/s

| Metric | Measured | Target | Status |
| --- | ---: | ---: | --- |
| `pp512` | `1937.86 +/- 26.12 t/s` | `>= 2000` | About 3% short |
| `tg256` | `79.17 +/- 0.11 t/s` | `>= 85` | About 7% short |

The prefill improvement relative to the recorded starting point was about
`+60%`. The target values were not fully reached, and the result should keep
the RTX 4090 hardware label.

## H20/sm90 Verification

The H20 compilation, regression and performance/portability experiments are
also my own follow-up work, distinct from the earlier RTX 4090 optimization
stage by hardware, model availability and evidence type.

Date: 2026-12-19

Environment on both servers:

- Ubuntu 22.04, x86_64
- 8x NVIDIA H20, about `97871 MiB` per GPU, compute capability `9.0`
- Driver `595.58.03`
- CUDA toolkit `13.2`, GCC `11.4.0`
- User-space CMake `3.31.6`
- Release build with CUDA and `CMAKE_CUDA_ARCHITECTURES=90`

Runs used GPU 1. The servers are shared, so variance is expected.

### Public 7B Fairy2i-W2 QAT Surrogate

Source: public `PKULab1806/Fairy2i-W2` weights on ModelScope.

```text
H20-24:
pp512: 3286.31 +/- 2.36 t/s
tg256:  208.97 +/- 0.54 t/s

H20-23:
pp512: 2496.73 +/- 652.47 t/s
tg256:  151.26 +/- 2.21 t/s
```

Deterministic greedy generation was compared with the official PyTorch QAT
reference using the same prompt and weights. Both produced the same short
response pattern:

```text
Hello, how are you?
I'm fine, thank you.
```

This validates the converted CUDA execution path against the reference
implementation. It does not validate the unavailable private 32B QAT weights.

### Public 32B Shape / Performance Experiment

Source: public `PKU-DS-LAB/FairyR1-32B` weights converted to the same
`tile64_v3` codes4 representation. This checkpoint was not trained with the
Fairy2i 2-bit QAT objective, so text quality degrades after direct conversion.

```text
H20-24:
pp512: 745.29 +/- 3.29 t/s
tg256:  57.48 +/- 0.52 t/s
```

This result is useful for shape, memory, dispatch, and throughput checks. It is
not a quality reproduction of the private 32B math model.

## Correctness Regression

The following tests passed after the CUDA build on the H20 servers:

- `test-fairy2i-sparse-transform`
- `test-fairy2i-sparse-transform-cuda`
- `test-fairy2i-pp-int8-path`

Observed non-aligned token coverage includes `n_tokens = 1, 3, 7, 63, 65`.
Most smaller shapes produced `max_abs_err = 0`; larger shapes reached up to
`0.0390625`, below the test threshold `0.08`.

## Reproduce Locally

The exact model files are intentionally excluded. The helper script only
records the reproducibility protocol:

```bash
scripts/run_llama_bench.sh /path/to/cmake-build/bin /path/to/model.gguf
```

The script:

1. unsets the forced BF16 fallback and experimental switches,
2. runs a warmup `pp512`,
3. runs `pp512` with five repeats,
4. runs `tg256` with five repeats,
5. writes raw tables to a local log under `benchmarks/`.

Always report the GPU, CUDA/driver version, model file, commit, warmup state,
and whether the model is the original QAT model or a public surrogate.

## Standalone Phase-Code GEMV Microbenchmark

Date: 2026-12-19

This experiment is separate from `llama-bench` end-to-end inference. It
implements the two-stage phase-code complex GEMV formula from scratch under
`cuda-lab/` and compares twelve kernel mappings, register/ILP variants, and
split-K/reduce paths.

Environment:

- H20-24, GPU 2 reported `0%` utilization and `0 MiB` used at experiment start
- NVIDIA H20, compute capability `9.0`, 78 SMs
- driver `595.58.03`, CUDA Toolkit `13.2`
- `sm_90`, `-O3`; eleven variants have no spills and `ilp4o4` intentionally tests
  the 44-byte spill trade-off

All twelve variants were compared element-by-element against a
double-precision CPU decoder on every shape. The worst absolute error was
`9.01e-4`; the worst peak-normalized error was `5.95e-6`.

| Shape | Packed MiB | `row_scalar` ms | Non-split `ilp4x4` ms | `split-K=2` ms | `split-K=4` ms | Best speedup vs `row_scalar` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1024 x 1024` | 1.01 | 0.1002 | **0.0101** | 0.0120 | 0.0165 | `9.91x` |
| `4096 x 4096` | 16.12 | 0.3843 | 0.0763 | **0.0695** | 0.0700 | `5.53x` |
| `11008 x 4096` | 43.34 | 0.3884 | **0.1650** | 0.1694 | 0.1704 | `2.35x` |
| `16384 x 4096` | 64.50 | 0.4140 | 0.2521 | 0.2503 | **0.2493** | `1.66x` |

Times are medians over 100-300 per-iteration CUDA events after warmup.
Shape-aware dispatch among non-split, `sk2`, and `sk4` is the final tuned
result: `1.66x-9.91x` faster than the row-per-thread baseline across the four
shapes. The intermediate A/B data show:

- `warp_row2_occ5`: 46 registers, no spill, slower on every shape.
- `warp_row2_ilp2`: 79 registers, no win.
- `warp_row2_ilp4`: 80 registers, faster than row2;
- `warp_row2_ilp4o4`: 64 registers, 44 bytes spill loads/stores, slower;
- `warp_row2_ilp4x4`: adds 128-bit activation loads, 78 registers, no spill.
- Split-K main kernels use 73 registers with no spills; reduce kernels use 14
  (`sk2`) or 18 (`sk4`) registers. Each timing includes both launches.
- `sk2` loses at `1024 x 1024`, wins about `9%` at `4096 x 4096`, loses at
  `11008 x 4096`, and `sk4` edges ahead at `16384 x 4096`. An independent
  500-iteration repeat at `4096 x 4096` measured `0.0697` vs `0.0762 ms`.

Nsight Compute `2026.1.1` is installed, but this shared environment rejects
hardware counter collection with `ERR_NVGPUCTRPERM`. No NCU counter metrics are
claimed; Nsight Systems API/kernel-node evidence is reported separately below.

Raw logs: [`cuda-lab/results/`](../cuda-lab/results/). Exact reproduction
command:

```bash
CUDA_VISIBLE_DEVICES=2 ./cuda-lab/run_h20_experiments.sh cuda-lab/results
```

This microbenchmark does not measure `llama.cpp` prefill or token-generation
throughput and must not be compared numerically with the RTX 4090 `pp512` /
`tg256` results above.

## Standalone Multi-Layer Runtime / CUDA Graph

The runtime prototype captures steady-state kernel work after all weight uploads
and workspace allocations. Capture/instantiate cost is one-time setup and is
excluded from replay timing. Both eager and graph execution run on the same
non-blocking stream and are checked element-by-element.

| Workload | Packed | Policy | Device kernels | Eager host launches | Graph host launches | Eager median | Graph median | Speedup |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `small8`: 8 x `1024 x 1024` | 8.06 MiB | non-split | 8 | 8 | 1 | 0.0582 ms | 0.0524 ms | `1.111x` |
| `square4`: 4 x `4096 x 4096` | 64.50 MiB | `sk2` | 8 | 8 | 1 | 0.2797 ms | 0.2746 ms | `1.019x` |

Sustained wall-clock speedups were `1.108x` and `1.022x`. Graph versus eager
max absolute error was `0` on both workloads. Raw logs are in
[`cuda-lab/results/*-runtime.txt`](../cuda-lab/results/). The result is
launch-bound as expected: the small stack has many short kernels per forward,
while the 4K stack has longer kernels and a smaller relative host-launch share.

### Nsight Systems Launch Validation

Nsight Systems 2025.6.3 is available on H20. Profiling uses
`--trace=cuda --cuda-graph-trace=node`, with a CUDA Profiler API capture range
that contains exactly one eager forward and one graph replay:

| Workload | `cudaLaunchKernel` | `cudaGraphLaunch` | GEMV node instances | Reduce node instances |
| --- | ---: | ---: | ---: | ---: |
| `small8` | 8 | 1 | 16 | 0 |
| `square4` | 8 | 1 | 8 | 8 |

This confirms two separate facts: Graph replay still executes the same device
kernels (16 instances across two small8 forwards; 8 GEMV + 8 reduce across two
square4 forwards), while host submission changes from eight explicit launches
to one `cudaGraphLaunch`. Profiler durations are not used as performance data;
the reported speedups remain CUDA-event/wall-clock measurements. Raw summaries:
[`nsys-small8-summary.txt`](../cuda-lab/results/nsys-small8-summary.txt) and
[`nsys-square4-summary.txt`](../cuda-lab/results/nsys-square4-summary.txt).

## Shared-Weight Concurrent Request Scheduler

The scheduler prototype keeps one 8-layer `1024 x 1024` model (8.06 MiB packed
weights) resident and read-only. Each of up to eight requests owns independent
input/output/partial buffers (3.00 MiB total for eight requests), a
non-blocking stream, and an 8-node CUDA Graph. All eight graph/eager outputs
matched exactly (`worst_max_abs = 0`).

| Requests | Sequential batch | Concurrent batch | Sequential req/s | Concurrent req/s | Batch speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0570 ms | 0.0569 ms | 17,546 | 17,566 | `1.001x` |
| 2 | 0.1087 ms | 0.0834 ms | 18,398 | 23,994 | `1.304x` |
| 4 | 0.2115 ms | 0.1298 ms | 18,911 | 30,827 | `1.630x` |
| 8 | 0.4173 ms | 0.2459 ms | 19,169 | 32,540 | `1.697x` |

At eight requests, concurrent submission raises throughput by about `1.85x`
over one request and reduces batch time by `1.697x` versus sequential graph
submission. Gains flatten after four requests, indicating GPU/cache saturation.
Raw log:
[`cuda-lab/results/*-scheduler.txt`](../cuda-lab/results/). This is an
in-process fixed-shape prototype, not a paged-KV or network serving scheduler.

Pinned-memory end-to-end batches add async H2D before the graph and async D2H
after it on each request stream, including final synchronization:

| Requests | Sequential I/O batch | Concurrent I/O batch | Sequential req/s | Concurrent req/s | Batch speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0635 ms | 0.0624 ms | 15,758 | 16,024 | `1.017x` |
| 2 | 0.1360 ms | 0.0958 ms | 14,707 | 20,871 | `1.419x` |
| 4 | 0.2774 ms | 0.1415 ms | 14,418 | 28,269 | `1.961x` |
| 8 | 0.5307 ms | 0.2617 ms | 15,074 | 30,570 | `2.028x` |

The eight-request concurrent I/O pipeline sustains `30.6k req/s`, about `94%`
of compute-only graph throughput. Sequential I/O incurs about 27% overhead over
compute-only, versus about 6% for the concurrent pipeline, showing that pinned
memory and independent streams overlap most transfers with compute. Pinned-I/O
outputs matched eager exactly (`worst_max_abs = 0`).

The 64-job burst queue reuses bounded slots and polls completion events. Latency
is measured from common burst arrival to D2H completion:

| Slots | 64-job total | Throughput | p50 latency | p95 latency | Speedup | Worst error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.0358 ms | 15,858 req/s | 2.0469 ms | 3.8871 ms | `1.000x` | 0 |
| 2 | 2.8233 ms | 22,668 req/s | 1.4384 ms | 2.6990 ms | `1.429x` | 0 |
| 4 | 2.0131 ms | 31,792 req/s | 1.0592 ms | 1.9496 ms | `2.005x` | 0 |
| 8 | 1.9082 ms | 33,539 req/s | 1.0117 ms | 1.8859 ms | `2.115x` | 0 |

Open-loop fixed-arrival injection (128 jobs, concurrency 8) gives:

| Offered req/s | Achieved req/s | p50 | p95 | Max queue |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | 10,002 | 0.1411 ms | 0.1444 ms | 0 |
| 20,000 | 19,852 | 0.0975 ms | 0.1440 ms | 0 |
| 28,571 | 28,124 | 0.1217 ms | 0.1592 ms | 0 |
| 33,333 | 32,494 | 0.1720 ms | 0.2327 ms | 0 |

At 20k offered req/s, concurrency `1/2/4/8` achieves
`12,265 / 19,736 / 19,856 / 19,858 req/s`, with max queue depth `64 / 2 / 0 / 0`
and p95 `3.99 / 0.184 / 0.143 / 0.143 ms`. One slot overloads; two slots are
enough to track this arrival rate. This finite in-process schedule is not a
network SLA benchmark.
