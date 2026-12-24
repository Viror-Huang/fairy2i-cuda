# Benchmark Logs

This directory is reserved for raw, machine-generated benchmark output.

Tracked evidence should include:

- benchmark command and commit
- GPU model, memory, driver, CUDA toolkit, and compiler
- model filename and hash
- warmup state and repeat count
- raw `llama-bench` table

Generated `.log` files are ignored by Git by default so large or accidental
outputs are not committed. Public summaries belong in
[`docs/benchmarks.md`](../docs/benchmarks.md).

The compact raw logs for the self-contained CUDA GEMV lab are kept under
[`cuda-lab/results/`](../cuda-lab/results/) because that experiment has no
model weights and its output files are small enough to audit directly.
