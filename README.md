# Fairy2i CUDA Optimization Portfolio

Independent personal portfolio for my work on low-bit Fairy2i inference in
`llama.cpp` / `ggml`. The original collaboration happened in a private
repository; this repository is a sanitized, standalone technical record and
does not contain private source code, model weights, or secrets.

Maintainer: Yiming Huang (`Viror-Huang`)

## What This Project Demonstrates

- Turning a research quantization format into a working CUDA inference path
- Understanding widely-linear complex layers and the phase codebook
  `{+1, -1, +i, -i}`
- Offline packing for NVIDIA sparse Tensor Core (`mma.sp`) execution
- Prefill/decode-specific kernel paths and CUDA Graph integration
- A standalone multi-layer runtime prototype with persistent packed weights,
  shape-aware dispatch, explicit streams, and CUDA Graph capture/replay
- A shared-weight multi-request scheduler prototype with per-request
  buffers/streams/graphs and concurrent throughput scaling
- Numerical regression testing against a BF16 fallback oracle
- Profiling, baseline design, negative experiments, and hardware-sensitive
  tuning

## Verified Results

The RTX 4090 optimization and the later H20 portability/verification work are
both my own work. The RTX 4090 figures below are historical results from my
phase in the original private collaboration; they were not rerun on H20 or in
this standalone repository.

| Environment | Model / scope | Prefill | Decode | Notes |
| --- | --- | ---: | ---: | --- |
| RTX 4090, `sm_89` | Original Fairy2i 32B codes4 | `pp512 = 1937.86 +/- 26.12 t/s` | `tg256 = 79.17 +/- 0.11 t/s` | Historical baseline `~1200-1300 t/s`, about `+60%` prefill improvement; goals `2000 / 85` were not fully reached |
| H20-24, `sm_90` | Public 7B Fairy2i-W2 QAT surrogate | `pp512 = 3286.31 +/- 2.36 t/s` | `tg256 = 208.97 +/- 0.54 t/s` | Deterministic greedy output matched the official PyTorch QAT implementation |
| H20-23, `sm_90` | Public 7B Fairy2i-W2 QAT surrogate | `pp512 = 2496.73 +/- 652.47 t/s` | `tg256 = 151.26 +/- 2.21 t/s` | Shared machine; large prefill variance |
| H20-24, `sm_90` | Public 32B FairyR1 conversion, shape/perf only | `pp512 = 745.29 +/- 3.29 t/s` | `tg256 = 57.48 +/- 0.52 t/s` | Not 2-bit-QAT trained for Fairy2i; output quality degrades, so this is not a quality claim |

The standalone CUDA lab also produced a fresh H20/sm90 microbenchmark. Its
twelve phase-code GEMV variants all passed the double-precision CPU oracle.
Shape-aware dispatch among the non-split kernel and split-K 2/4 was
`1.66x-9.91x` faster than the lab's row-per-thread baseline across 1.0-64.5 MiB
packed working sets. The tuning compared coalescing, row reuse, occupancy,
ILP accumulators, spill trade-offs, vector activation loads, and split-K plus
reduce overhead. This is a separate, reproducible GEMV experiment, not an
end-to-end `llama.cpp` number.

The standalone runtime layer adds persistent weights, per-layer workspaces, a
shape-aware planner, explicit stream plumbing, and CUDA Graph capture/replay.
On H20, graph replay reduced 8 eager host launches to 1 and measured
`1.111x` / `1.019x` event-time speedups on the two synthetic multi-layer
workloads, with exact eager-equivalence.

The shared-weight scheduler lab then ran up to eight independent requests
against one resident model. Concurrent graph submission was `1.697x` faster
than sequential submission at eight requests (`32.5k` versus `19.2k req/s`),
with exact graph/eager agreement for all requests.

Adding pinned host buffers and per-request `H2D -> Graph -> D2H` streams raised
the end-to-end eight-request batch speedup to `2.028x` (`30.6k req/s`), about
`94%` of compute-only graph throughput. A 64-job burst queue with event-driven
slot reuse reached `33.5k req/s`, cut p95 queue latency from `3.89` to
`1.89 ms`, and produced zero output error. In a 128-job open-loop run at
20k offered req/s, one slot saturated at `12.3k req/s` with queue depth 64,
while two slots met the offered load at `19.7k req/s`.

## Repository Map

- [Architecture](docs/architecture.md): widely-linear decomposition, code4
  packing, SPMMA dataflow, K3 prefill, and decode paths
- [Benchmarks](docs/benchmarks.md): exact hardware, commands, raw table values,
  and interpretation boundaries
- [Experiments](docs/experiments.md): bug fixes, rejected ideas, and
  hardware-sensitive tuning
- [Interview Guide](docs/interview-guide.md): three-minute pitch, whiteboard
  derivations, and deep-dive questions
- [中文简历写法](docs/resume-bullets.md): 可直接复制的 4 行主推版与 3 行极简版
- [原简历主张对照](docs/claim-status.md): 历史工作、当前复现和新增扩展的逐条边界
- [Provenance and Boundaries](docs/provenance-and-boundaries.md): private
  collaboration context and what is intentionally not included
- [Reference Math](reference/widely_linear.py): standalone pure-Python model of
  the widely-linear transform and two-stage phase quantization
- [CUDA Lab](cuda-lab/README.md): independent from-scratch phase-code complex
  GEMV kernels, CPU oracle, and H20 experiment harness
- [Runtime Layer](docs/runtime-layer.md): standalone multi-layer runtime and
  eager-versus-CUDA-Graph plus shared-weight request concurrency measurements

## Quick Checks

No third-party Python dependency is required for the reference tests:

```bash
make verify
```

This runs:

- the pure-Python widely-linear reference tests,
- benchmark-table parser tests,
- the CPU oracle for the standalone CUDA phase-code GEMV lab,
- machine-checked evidence parsing of the raw H20 operator/runtime/scheduler logs,
- Python compilation checks,
- shell syntax checks,
- and the deterministic reference demo.

The same verification runs in GitHub Actions on every push.

Print the evidence summary directly:

```bash
make evidence
```

To normalize raw `llama-bench` logs:

```bash
python3 scripts/summarize_bench.py benchmarks/run.log
```

## Scope and Integrity Notes

- The Fairy2i algorithm and original `llama.cpp` work are not claimed as my
  invention. My contribution was second-stage CUDA/runtime optimization and
  verification on top of the original implementation.
- The original 32B QAT weights were private and are not redistributed here.
- The H20 runs used public surrogate models to test the real CUDA path,
  correctness, and cross-architecture behavior. They do not prove that the
  original RTX 4090 QAT quality result can be reproduced on H20.
- Historical commits on the private collaboration branch used an AI coding
  assistant (`Co-authored-by: Cursor`). I should be able to explain every
  design decision, kernel dataflow, benchmark result, and failed experiment in
  an interview.

## License

MIT License. See `LICENSE`.
