# Standalone Runtime and Scheduler Layer

The operator lab answers how fast one phase-code GEMV kernel runs. The
`phase_runtime_lab` binary adds a small system layer around the same kernels:

1. **Offline materialization**: generate and pack each layer's phase codes and
   tile scales before execution, then upload the packed tensors once.
2. **Persistent weights**: keep every layer's packed codes, scales, partial
   buffer, input buffer, and output buffer resident on the GPU.
3. **Planner / dispatcher**: choose non-split, split-K 2, or split-K 4 from the
   layer's `M` dimension using the H20 sweep results.
4. **Explicit stream**: all launches take a `cudaStream_t`; the runtime uses a
   dedicated non-blocking stream.
5. **CUDA Graph capture/replay**: capture only steady-state kernel work after
   allocation and initialization, instantiate once, then replay one host call
   for the entire multi-layer forward.
6. **Correctness gate**: execute the same multi-layer chain through eager and
   graph replay, compare the final complex outputs element by element, and
   reject any mismatch.

## Dataflow

```text
host synthetic weights
  -> packed codes + tile scales per layer
  -> cudaMemcpy once at initialization
  -> resident layer buffers

input -> layer0.x -> layer0.y == layer1.x -> ... -> final y

shape-aware planner:
  M >= 12288          -> split-K 4
  3072 <= M < 8192    -> split-K 2
  otherwise           -> non-split ILP4 + float4
```

Each layer owns its `x`, `y`, and partial buffers. That makes the ping-pong
activation handoff pointer-stable, which is a requirement for capturing a
multi-layer graph. Capture happens after all allocations and copies are done;
replay contains only kernels.

## H20 Results

Raw logs: [`cuda-lab/results/*-runtime.txt`](../cuda-lab/results/).
Environment: H20-24 GPU 2, `sm_90`, CUDA Toolkit 13.2, driver 595.58.03.

| Workload | Layers / shape | Packed | Policy | Device kernels | Eager host launches | Graph host launches | Eager event | Graph event | Event speedup |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `small8` | 8 x `1024 x 1024` | 8.06 MiB | non-split | 8 | 8 | 1 | 0.0582 ms | 0.0524 ms | `1.111x` |
| `square4` | 4 x `4096 x 4096` | 64.50 MiB | `sk2` | 8 | 8 | 1 | 0.2797 ms | 0.2746 ms | `1.019x` |

Sustained wall-clock speedups were `1.108x` and `1.022x`. Graph replay and eager
output matched exactly (`max_abs = 0`, `peak_rel = 0`) on both workloads.

### Why the Small Stack Gains More

`small8` is launch-bound: eight layers of roughly 10 microseconds each are
separated by host submission gaps. Replacing eight eager launches with one
graph launch removes a larger fraction of the forward latency.

`square4` has two effects at once:

- the planner selects split-K2, so each layer issues two kernels;
- with four layers, the graph contains eight device kernels but only one host
  launch.

Its per-kernel work is much larger, so launch savings are a smaller fraction
of total time. This is the expected systems result: CUDA Graph helps most when
the graph has many launches relative to kernel duration. It is not a replacement
for good kernels; it removes host-side dispatch overhead around them.

### Nsight Systems API / kernel validation

Nsight Compute hardware counters are blocked on the shared H20, but Nsight
Systems 2025.6.3 records the CUDA API and kernel timeline. Capture uses
`--cuda-graph-trace=node` and a `cudaProfilerApi` range containing exactly one
eager forward plus one graph replay:

| Workload | `cudaLaunchKernel` calls | `cudaGraphLaunch` calls | GEMV kernel instances | Reduce kernel instances |
| --- | ---: | ---: | ---: | ---: |
| `small8` | 8 | 1 | 16 | 0 |
| `square4` | 8 | 1 | 8 | 8 |

`small8` has eight GEMV kernels per forward, so eager plus graph replay produce
16 node instances while host submission drops from eight explicit launches to
one `cudaGraphLaunch`. `square4` has four split-K2 layers: each forward is four
GEMV + four reduce nodes, so the two captured forwards produce 8 + 8 node
instances. Nsight Systems durations include profiling overhead and are not used
for performance claims; timing remains CUDA-event/wall-clock based.

Raw summaries: [`cuda-lab/results/nsys-small8-summary.txt`](../cuda-lab/results/nsys-small8-summary.txt)
and [`nsys-square4-summary.txt`](../cuda-lab/results/nsys-square4-summary.txt).
Reproduce with:

```bash
./cuda-lab/profile_runtime_nsys.sh cuda-lab/results
```

## Shared-Weight Concurrent Requests

`phase_scheduler_lab` isolates multi-request resource ownership. One 8-layer
`1024^2` model (8.06 MiB packed weights) stays resident and read-only. Each
request owns:

- its own input/output/partial buffers across all eight layers;
- a dedicated non-blocking stream;
- one CUDA Graph with 8 kernel nodes and fixed pointers into its buffers.

Eight requests add 3.00 MiB of request buffers in total; weights are not
duplicated. All eight graph outputs matched their eager references exactly
(`worst_max_abs = 0`).

| Requests | Sequential batch | Concurrent batch | Sequential req/s | Concurrent req/s | Batch speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0570 ms | 0.0569 ms | 17,546 | 17,566 | `1.001x` |
| 2 | 0.1087 ms | 0.0834 ms | 18,398 | 23,994 | `1.304x` |
| 4 | 0.2115 ms | 0.1298 ms | 18,911 | 30,827 | `1.630x` |
| 8 | 0.4173 ms | 0.2459 ms | 19,169 | 32,540 | `1.697x` |

Sequential submission reuses one stream, so graphs execute one after another.
Concurrent submission launches each request's graph on its own stream. With
short `1024^2` layer kernels the single-request grid underfills the 78-SM H20;
interleaving independent graphs fills otherwise idle SMs and raises throughput
from about `17.6k` to `32.5k req/s` (`1.85x` over one request). Gains flatten
after four requests, a useful sign that the GPU is approaching saturation
rather than scaling linearly with streams.

### Pinned-memory I/O pipeline

The same request states also own pinned host input/output buffers. A batch item
is queued as `cudaMemcpyAsync(H2D) -> cudaGraphLaunch -> cudaMemcpyAsync(D2H)`
on a stream. The table includes H2D, graph execution, D2H, and final sync:

| Requests | Sequential I/O batch | Concurrent I/O batch | Sequential req/s | Concurrent req/s | Batch speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0635 ms | 0.0624 ms | 15,758 | 16,024 | `1.017x` |
| 2 | 0.1360 ms | 0.0958 ms | 14,707 | 20,871 | `1.419x` |
| 4 | 0.2774 ms | 0.1415 ms | 14,418 | 28,269 | `1.961x` |
| 8 | 0.5307 ms | 0.2617 ms | 15,074 | 30,570 | `2.028x` |

At eight requests, end-to-end concurrent throughput is `30.6k req/s`, about
`94%` of the compute-only graph result (`32.5k req/s`). Sequential I/O pays
about 27% over compute-only (`0.5307 / 0.4173`); concurrent I/O pays about 6%
(`0.2617 / 0.2459`), showing that pinned host memory and independent streams
overlap most of the small transfers with compute. All eight pinned-I/O outputs
matched eager exactly.

### Bounded queue and tail latency

The burst queue presents 64 jobs simultaneously to a pool of 1/2/4/8 slots.
Slots reuse their pinned buffers and graphs; completion is detected with
`cudaEventQuery`, and latency is measured from burst arrival to D2H completion:

| Slots | 64-job total | Throughput | p50 latency | p95 latency | Speedup | Worst error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.0358 ms | 15,858 req/s | 2.0469 ms | 3.8871 ms | `1.000x` | 0 |
| 2 | 2.8233 ms | 22,668 req/s | 1.4384 ms | 2.6990 ms | `1.429x` | 0 |
| 4 | 2.0131 ms | 31,792 req/s | 1.0592 ms | 1.9496 ms | `2.005x` | 0 |
| 8 | 1.9082 ms | 33,539 req/s | 1.0117 ms | 1.8859 ms | `2.115x` | 0 |

Eight slots reduce burst p95 by about 51% while raising throughput `2.11x` over
one slot. Most of the gain appears by four slots; extra slots mainly shave the
tail. This is the latency/throughput trade-off a small scheduler needs to make
explicit.

### Open-loop arrival sweep

The open-loop mode injects 128 jobs at fixed intervals and measures scheduling
from nominal arrival to D2H completion. At concurrency 8:

| Offered req/s | Achieved req/s | p50 latency | p95 latency | Max queue |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | 10,002 | 0.1411 ms | 0.1444 ms | 0 |
| 20,000 | 19,852 | 0.0975 ms | 0.1440 ms | 0 |
| 28,571 | 28,124 | 0.1217 ms | 0.1592 ms | 0 |
| 33,333 | 32,494 | 0.1720 ms | 0.2327 ms | 0 |

At 20k offered req/s, one slot cannot sustain the load:

| Slots | Achieved req/s | p50 latency | p95 latency | Max queue |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 12,265 | 3.1972 ms | 3.9939 ms | 64 |
| 2 | 19,736 | 0.1344 ms | 0.1840 ms | 2 |
| 4 | 19,856 | 0.0958 ms | 0.1434 ms | 0 |
| 8 | 19,858 | 0.0955 ms | 0.1434 ms | 0 |

One slot saturates well below 20k and the queue grows to 64; two slots are
enough to track the arrival schedule. Extra slots do not increase achieved
throughput when the offered rate is already met. This is an in-process fixed
inter-arrival simulation with host timing jitter, not a network load generator.

## What Is and Is Not Included

Included in this lab:

- persistent packed weights and per-layer buffers;
- a deterministic planner/dispatcher derived from measured shape regimes;
- explicit stream plumbing;
- graph capture, instantiation, replay, and eager-equivalence validation;
- event timing plus sustained wall-clock timing.
- shared read-only weights, per-request buffer/stream/graph isolation, and
  sequential-versus-concurrent batch scheduling for up to eight requests.
- a 64-job finite burst queue with bounded-slot reuse, completion-event
  polling, throughput, and arrival-to-completion p50/p95 latency.
- a finite 128-job fixed-interval open-loop load/capacity sweep with queue-depth
  and p50/p95 arrival-to-completion latency.

Not included:

- a GGUF parser, tokenizer, KV cache, attention path, or sampling;
- a network request queue, admission control, or paged-KV scheduler;
- a network load generator, indefinite open-loop stability model, or production
  tail-latency SLA;
- capture of dynamic allocations, `cudaMemcpy`, or input packing;
- a claim that these synthetic stacks are model-quality benchmarks.

The production collaboration did the larger `llama.cpp` integration and graph
pack bypass. This standalone runtime makes the same systems trade-offs
inspectable on a small synthetic stack.
