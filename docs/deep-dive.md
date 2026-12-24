# Technical Deep Dive

## 1. One Complex Coefficient, Two Views

Take a real 2x2 block matrix with even halves:

```text
A = [ A11  A12 ]
    [ A21  A22 ]
```

The widely-linear transform writes it as two complex matrices `U` and `W`.
The real and imaginary outputs of `y = Ux + W conj(x)` reproduce the four real
blocks. The algebra is lossless. Once the complex coefficients are quantized,
the error is the distance between a complex value and a scaled fourth root of
unity.

## 2. Phase Quantization and Residual

For each complex matrix entry:

```text
c = r + i*j
```

Choose the dominant axis and encode one of four phases:

```text
code 0: -scale_real    code 1: +scale_real
code 2: -scale_imag    code 3: +scale_imag
```

The first stage approximates `c` with `q0`. The residual `c - q0` is
quantized again to `q1`, giving:

```text
c ~= q0 + q1
```

The `tile64` layout makes the scale granularity explicit: one real scale and
one imaginary scale per 64x64 tile. The QAT-style reference instead uses a
global matrix scale; the conversion tooling must preserve the intended scale
semantics for the checkpoint being converted.

## 3. Packing for Sparse MMA

The four logical code streams are:

```text
U0, U1, W0, W1
```

The kernel consumes a `code4` word containing one element from each stream in
the expected fragment order. This avoids four independent gather streams in the
hot path. In a production port, write the packing as an invariant:

```text
packed_word(stream, row_group, slice64, lane)
    == the four code bytes required by the MMA fragment
```

The exact index equation should be checked with a CPU reference and a CUDA
probe for:

- a full tile,
- the last partial M block,
- the last partial K slice,
- non-8-aligned token columns.

## 4. Scale Parameter Packing

For each tile and branch/stage, the host packs a base magnitude and signed
int8 ratios:

```text
base = max(abs(scale_real), abs(scale_imag))
ratio_real = round(scale_real / base * 127)
ratio_imag = round(scale_imag / base * 127)
```

The base is a float, the ratios are s8. This reduces storage and kernel
conversion work, but it introduces a small quantization error. The test plan
should compare:

1. exact float reference,
2. packed scale reconstruction,
3. BF16 fallback,
4. int8 SPMMA output.

## 5. Warp Convergence Around `mma.sp`

Pseudo-code for an unsafe implementation:

```text
if token_column_is_padding:
    return                 # BAD: partial warp reaches mma.sp
mma.sp(...)
```

Safe implementation:

```text
if token_column_is_padding:
    b_frag = zero_fragment
    x_scale = 0
mma.sp(...)                # all lanes arrive
```

The second version may execute redundant arithmetic for padding, but it is
correct and avoids a hardware deadlock.

## 6. Performance Investigation Map

```text
                    +----------------------+
                    | wlinear kernel time  |
                    +----------+-----------+
                               |
              +----------------+----------------+
              |                                 |
       compute / scoreboard             memory / cache
              |                                 |
   SM throughput, warp active        L2/DRAM throughput, reuse
              |                                 |
   K3 layout, gpb, launch_bounds     code4 layout, prefetch, split-K
```

Do not optimize a kernel named in a profile without first proving its share of
the total graph time. For the historical RTX 4090 report, the documented
kernel-share decomposition was dominated by the wlinear path; attention was
only a small share. That conclusion is workload- and GPU-specific.

## 7. Phase-Code GEMV Reuse

For a phase code `c` and complex input `x = x_r + i x_i`, the four phase
choices contribute one of:

```text
c = 0: -s_r * x
c = 1: +s_r * x
c = 2: -i*s_i * x = s_i * (x_i - i*x_r)
c = 3: +i*s_i * x = s_i * (-x_i + i*x_r)
```

The W branch applies the same rule to `conj(x)`. The decode can therefore be
implemented branchlessly as two selects (axis and sign) followed by two FMAs,
with no dequantized weight materialized in memory.

The standalone lab exposes a second bottleneck: activations and tile scales are
shared across rows. A single-row warp reloads `x` once per output row, while a
two-row warp keeps two rows' accumulators and reuses each activation load and
each `64 x 64` scale lookup across both rows. On H20 this cut the `64.5 MiB`
shape from `0.4140 ms` (one thread per row) and `0.4660 ms` (one row per warp)
to `0.2549 ms`, with 64 registers and no spills.

The follow-up tuning separates occupancy from instruction-level parallelism:

- `occ5` cuts row2 to 46 registers but slows every shape.
- `ilp4` gives each of the four streams its own accumulator pair, breaking the
  FMA dependency chain and improving all shapes with 80 registers.
- forcing ILP4 to 64 registers spills 44 bytes and regresses.
- `ilp4x4` uses 128-bit `float4` activation reads, lands at 78 registers with
  no spill.
- split-K 2/4 creates multiple partial results per row and a small reduce
  kernel. The split main kernels use 73 registers; reduces use 14/18. Extra
  launch/reduce cost loses at `1024 x 1024`, while `sk2` wins about `9%` at
  `4096 x 4096` and `sk4` is slightly ahead at `16384 x 4096`.

Shape-aware dispatch among non-split, `sk2`, and `sk4` reaches
`0.0101 / 0.0695 / 0.1650 / 0.2493 ms` across the four shapes, or
`9.91x / 5.53x / 2.35x / 1.66x` over the baseline.

The raw code and timings are in [`cuda-lab/`](../cuda-lab/README.md).

## 8. From Operator to Runtime

The standalone `phase_runtime_lab` keeps the operator kernels but adds:

- one-time packed weight upload and per-layer persistent storage;
- stable input/output/partial buffers so activation handoff is pointer-stable;
- a planner that dispatches measured shape regimes to non-split, `sk2`, or
  `sk4`;
- an explicit non-blocking stream;
- capture after allocation/copy, then `cudaGraphLaunch` for replay.

On H20, `small8` (8 x `1024^2`) had 8 device kernels and 8 eager host launches;
graph replay used 1 host launch and reduced median event time from `0.0582` to
`0.0524 ms` (`1.111x`). `square4` (4 x `4096^2`, each split-K2 = 2 kernels)
also went from 8 eager host launches to 1, with `0.2797 -> 0.2746 ms`
(`1.019x`). Both graph outputs matched eager exactly (`max_abs = 0`). The
smaller gain on the larger stack is expected: launch gaps are a smaller share
of longer kernels.

`phase_scheduler_lab` takes the runtime one step further: one 8-layer model is
shared read-only by up to eight requests, each with private activation/partial
buffers, a non-blocking stream, and its own 8-node graph. Sequential graph
submission at eight requests reaches `19.2k req/s`; concurrent stream
submission reaches `32.5k req/s` and cuts batch time from `0.4173` to
`0.2459 ms` (`1.697x`). The curve flattens after four requests, showing that
extra streams stop helping once shared compute/cache saturate. All eight
requests matched eager output exactly.

Each request also has pinned host input/output buffers. Queuing
`H2D -> Graph -> D2H` on its stream makes the eight-request end-to-end batch
`0.2617 ms` versus `0.5307 ms` on one sequential stream (`2.028x`), sustaining
`30.6k req/s`. That is about 94% of compute-only graph throughput: the pinned
pipeline adds only ~6% overhead, while the sequential I/O queue pays ~27%.
Pinned host memory permits real asynchronous copies, and independent streams
overlap one request's transfers with another's kernels. Pinned-I/O outputs also
matched eager exactly.

For a 64-job burst, slots poll a completion event and are reused immediately.
With 1/2/4/8 slots, throughput is `15.9k / 22.7k / 31.8k / 33.5k req/s`, and
p95 latency from batch arrival falls from `3.89` to `1.89 ms`. Most of the gain
arrives by four slots; eight slots mainly improve tail latency. All 64 outputs
matched eager exactly.

Open-loop injection of 128 jobs at 20k offered req/s makes the capacity limit
visible: one slot achieves only `12.3k req/s`, reaches queue depth 64, and p95
latency `3.99 ms`; two slots track the load at `19.7k req/s`, queue depth 2,
and p95 `0.184 ms`; four/eight slots remove the queue. At concurrency 8, loads
from 10k to 33.3k req/s remain stable, with p95 rising from `0.144` to
`0.233 ms`. This is a finite in-process arrival schedule, not a network SLA.

## 9. Benchmark Discipline

For every performance number, record:

- exact GPU and compute capability
- driver and CUDA toolkit
- model identity and whether it is QAT or a public surrogate
- launch flags such as `-ngl 999`
- warmup state
- repeat count and mean +/- standard deviation
- whether any fallback/experimental environment variable is set

`scripts/summarize_bench.py` parses Markdown tables into normalized rows so
comparisons can be audited instead of copied by hand.
