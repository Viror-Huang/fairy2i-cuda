# Reference llama-bench Rows

These are the exact table rows used in the public summary. The RTX 4090 row is
a historical private-project result; the H20 rows were collected during the
separate portability check described in
[`docs/benchmarks.md`](../docs/benchmarks.md).

```text
| model | size | params | backend | ngl | test | t/s |
| --- | ---: | ---: | --- | --: | --- | ---: |
| RTX 4090 fairy2i 32B BF16 (original codes4) | 16.42 GiB | 16.83 B | CUDA | 999 | pp512 | 1937.86 ± 26.12 |
| RTX 4090 fairy2i 32B BF16 (original codes4) | 16.42 GiB | 16.83 B | CUDA | 999 | tg256 | 79.17 ± 0.11 |
| H20-24 fairy2i 7B BF16 (public QAT surrogate) | 3.38 GiB | 3.50 B | CUDA | 999 | pp512 | 3286.31 ± 2.36 |
| H20-24 fairy2i 7B BF16 (public QAT surrogate) | 3.38 GiB | 3.50 B | CUDA | 999 | tg256 | 208.97 ± 0.54 |
| H20-23 fairy2i 7B BF16 (public QAT surrogate) | 3.38 GiB | 3.50 B | CUDA | 999 | pp512 | 2496.73 ± 652.47 |
| H20-23 fairy2i 7B BF16 (public QAT surrogate) | 3.38 GiB | 3.50 B | CUDA | 999 | tg256 | 151.26 ± 2.21 |
| H20-24 fairy2i 32B BF16 (public R1 conversion, perf only) | 16.42 GiB | 16.83 B | CUDA | 999 | pp512 | 745.29 ± 3.29 |
| H20-24 fairy2i 32B BF16 (public R1 conversion, perf only) | 16.42 GiB | 16.83 B | CUDA | 999 | tg256 | 57.48 ± 0.52 |
```

The environment prefix is placed in the model column so these rows remain
compatible with the standard 7-column `llama-bench` table format.
