#!/usr/bin/env python3
"""Parse raw H20 logs into a concise, machine-checked evidence report."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


OPERATOR_ROW = re.compile(
    r"^(?P<variant>[a-z0-9_]+)\s+"
    r"(?P<median>[0-9.]+)\s+(?P<min>[0-9.]+)\s+"
    r"(?P<p95>[0-9.]+)\s+(?P<max>[0-9.]+)\s+"
    r"(?P<gbps>[0-9.]+)\s+speedup=(?P<speedup>[0-9.]+)x$"
)
SHAPE = re.compile(r"shape=(?P<m>\d+)x(?P<k>\d+) packed=(?P<packed>[0-9.]+)MiB")
TIMING_ROW = re.compile(
    r"^\s*(?P<label>(?:eager|cuda_graph))\s+"
    r"(?P<median>[0-9.]+)\s+(?P<min>[0-9.]+)\s+"
    r"(?P<p95>[0-9.]+)\s+(?P<max>[0-9.]+)\s+(?P<wall>[0-9.]+)$"
)
REQUEST_ROW = re.compile(
    r"^\s*(?P<count>\d+)\s+(?P<sequential>[0-9.]+)\s+"
    r"(?P<concurrent>[0-9.]+)\s+(?P<seq_rps>[0-9.]+)\s+"
    r"(?P<conc_rps>[0-9.]+)\s+(?P<speedup>[0-9.]+)x\s*$"
)
BURST_ROW = re.compile(
    r"^\s*(?P<slots>\d+)\s+(?P<total>[0-9.]+)\s+(?P<rps>[0-9.]+)\s+"
    r"(?P<p50>[0-9.]+)\s+(?P<p95>[0-9.]+)\s+(?P<speedup>[0-9.]+)x\s+"
    r"(?P<error>[0-9.eE+-]+)\s*$"
)
NUMERIC_ROW = re.compile(r"^\s*(?P<fields>(?:[0-9]+(?:\.[0-9]+)?\s*)+)$")
HISTORY_ROW = re.compile(
    r"^\| (?P<label>[^|]+?) \| [^|]+ \| [^|]+ \| CUDA \| 999 \| "
    r"(?P<test>pp512|tg256) \| (?P<mean>[0-9.]+) ± (?P<std>[0-9.]+) \|$"
)
NSYS_API_ROW = re.compile(
    r"^\s*[0-9.]+\s+[\d,]+\s+(?P<calls>\d+)\s+.*\s"
    r"(?P<api>cudaLaunchKernel|cudaGraphLaunch\S*)\s*$"
)


def _number_fields(line: str) -> list[float]:
    match = NUMERIC_ROW.match(line)
    if not match:
        return []
    return [float(token) for token in match.group("fields").split()]


def _section(text: str, start: str, end: str | None = None) -> str:
    begin = text.find(start)
    if begin < 0:
        raise ValueError(f"missing section marker: {start}")
    begin += len(start)
    finish = text.find(end, begin) if end is not None else -1
    return text[begin:] if finish < 0 else text[begin:finish]


def parse_operator_log(text: str) -> dict[str, Any]:
    shape_match = SHAPE.search(text)
    if not shape_match:
        raise ValueError("operator log is missing a shape line")
    rows: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        match = OPERATOR_ROW.match(line.strip())
        if not match:
            continue
        rows[match.group("variant")] = {
            "median_ms": float(match.group("median")),
            "gbps": float(match.group("gbps")),
            "speedup": float(match.group("speedup")),
        }
    if "row_scalar" not in rows:
        raise ValueError("operator log is missing row_scalar baseline")
    best_name, best_row = max(
        rows.items(),
        key=lambda item: (item[1]["speedup"], -item[1]["median_ms"]),
    )
    shape = f"{shape_match.group('m')}x{shape_match.group('k')}"
    return {
        "shape": shape,
        "packed_mib": float(shape_match.group("packed")),
        "baseline_ms": rows["row_scalar"]["median_ms"],
        "best_variant": best_name,
        "best_ms": best_row["median_ms"],
        "best_speedup": best_row["speedup"],
        "rows": rows,
    }


def parse_runtime_log(text: str) -> dict[str, dict[str, float]]:
    workloads: dict[str, dict[str, float]] = {}
    for block in text.split("workload=")[1:]:
        name = block.splitlines()[0].split()[0]
        rows = {}
        for line in block.splitlines():
            match = TIMING_ROW.match(line)
            if match:
                rows[match.group("label")] = {
                    "median_ms": float(match.group("median")),
                    "wall_ms": float(match.group("wall")),
                }
        speed = re.search(
            r"graph_speedup event=([0-9.]+)x wall=([0-9.]+)x", block)
        verify = re.search(r"verify graph_vs_eager max_abs=([0-9.e+-]+)", block)
        if not speed or "eager" not in rows or "cuda_graph" not in rows:
            raise ValueError(f"incomplete runtime block for {name}")
        workloads[name] = {
            "eager_ms": rows["eager"]["median_ms"],
            "graph_ms": rows["cuda_graph"]["median_ms"],
            "event_speedup": float(speed.group(1)),
            "wall_speedup": float(speed.group(2)),
            "max_abs": float(verify.group(1)) if verify else -1.0,
        }
    if len(workloads) < 2:
        raise ValueError("runtime log must contain at least two workloads")
    return workloads


def _parse_request_rows(text: str) -> dict[int, dict[str, float]]:
    result: dict[int, dict[str, float]] = {}
    for line in text.splitlines():
        match = REQUEST_ROW.match(line)
        if match:
            result[int(match.group("count"))] = {
                "sequential_ms": float(match.group("sequential")),
                "concurrent_ms": float(match.group("concurrent")),
                "sequential_rps": float(match.group("seq_rps")),
                "concurrent_rps": float(match.group("conc_rps")),
                "speedup": float(match.group("speedup")),
            }
    return result


def _parse_burst_rows(text: str) -> dict[int, dict[str, float]]:
    result: dict[int, dict[str, float]] = {}
    for line in text.splitlines():
        match = BURST_ROW.match(line)
        if match:
            result[int(match.group("slots"))] = {
                "total_ms": float(match.group("total")),
                "throughput_rps": float(match.group("rps")),
                "p50_ms": float(match.group("p50")),
                "p95_ms": float(match.group("p95")),
                "speedup": float(match.group("speedup")),
                "worst_error": float(match.group("error")),
            }
    return result


def _parse_open_loop_rows(text: str) -> tuple[
    dict[int, dict[str, float]], dict[int, dict[str, float]]
]:
    load_sweep: dict[int, dict[str, float]] = {}
    concurrency_sweep: dict[int, dict[str, float]] = {}
    for line in text.splitlines():
        values = _number_fields(line)
        if len(values) != 6:
            continue
        row = {
            "offered_rps": values[0],
            "achieved_rps": values[1],
            "p50_ms": values[2],
            "p95_ms": values[3],
            "max_queue": values[4],
            "worst_error": values[5],
        }
        if values[0] >= 10000:
            load_sweep[int(values[0])] = row
        elif values[0].is_integer() and int(values[0]) in (1, 2, 4, 8):
            concurrency_sweep[int(values[0])] = row
    return load_sweep, concurrency_sweep


def parse_scheduler_log(text: str) -> dict[str, Any]:
    compute = _parse_request_rows(
        _section(text, "requests  sequential_ms", "burst_queue:"))
    burst = _parse_burst_rows(
        _section(text, "burst_queue:", "verify burst_queue"))
    load_sweep, concurrency_sweep = _parse_open_loop_rows(
        _section(text, "open_loop:", "verify open_loop"))
    io_marker = text.find("pinned_io_batch:")
    if io_marker < 0:
        raise ValueError("scheduler log is missing pinned_io_batch section")
    io = _parse_request_rows(text[io_marker:])
    if not compute or not burst or not load_sweep or not concurrency_sweep or not io:
        raise ValueError("scheduler log is missing one or more evidence tables")
    return {
        "compute": compute,
        "pinned_io": io,
        "burst": burst,
        "open_loop_load": load_sweep,
        "open_loop_concurrency": concurrency_sweep,
    }


def parse_historical_rows(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        match = HISTORY_ROW.match(line.strip())
        if match:
            rows.append(
                {
                    "label": match.group("label").strip(),
                    "test": match.group("test"),
                    "mean": float(match.group("mean")),
                    "std": float(match.group("std")),
                }
            )
    if len(rows) != 8:
        raise ValueError("expected eight reference llama-bench rows")
    return rows


def parse_nsys_summary(text: str) -> dict[str, Any]:
    api_calls: dict[str, int] = {}
    kernel_instances = {"gemv": 0, "reduce": 0}
    for line in text.splitlines():
        api_match = NSYS_API_ROW.match(line)
        if api_match:
            name = (
                "graph_launch"
                if api_match.group("api").startswith("cudaGraphLaunch")
                else api_match.group("api")
            )
            api_calls[name] = int(api_match.group("calls"))
            continue
        if not re.match(r"^\s*[0-9.]+\s+[\d,]+", line):
            continue
        tokens = line.split()
        if len(tokens) < 3:
            continue
        try:
            instances = int(tokens[2].replace(",", ""))
        except ValueError:
            continue
        if "gemv_warp_row2" in line:
            kernel_instances["gemv"] += instances
        elif "reduce_split_k" in line:
            kernel_instances["reduce"] += instances
    if "cudaLaunchKernel" not in api_calls or "graph_launch" not in api_calls:
        raise ValueError("Nsight Systems summary is missing CUDA launch rows")
    if kernel_instances["gemv"] <= 0:
        raise ValueError("Nsight Systems summary is missing GEMV kernel rows")
    return {
        "api_calls": api_calls,
        "kernel_instances": kernel_instances,
    }


def build_report(
    results_dir: Path,
    historical_path: Path | None = None,
) -> dict[str, Any]:
    operator = {}
    for path in sorted(results_dir.glob("*-gpu*-m*-k*.txt")):
        if path.name.startswith("replicate-"):
            continue
        parsed = parse_operator_log(path.read_text(encoding="utf-8"))
        operator[parsed["shape"]] = parsed

    runtime_paths = sorted(results_dir.glob("*-runtime.txt"))
    scheduler_paths = sorted(results_dir.glob("*-scheduler.txt"))
    if len(operator) != 4 or not runtime_paths or not scheduler_paths:
        raise ValueError("expected four operator logs, a runtime log, and a scheduler log")
    report = {
        "operator": operator,
        "runtime": parse_runtime_log(runtime_paths[-1].read_text(encoding="utf-8")),
        "scheduler": parse_scheduler_log(
            scheduler_paths[-1].read_text(encoding="utf-8")),
    }
    if historical_path is not None:
        report["historical"] = parse_historical_rows(
            historical_path.read_text(encoding="utf-8"))
    nsys = {}
    for path in sorted(results_dir.glob("nsys-*-summary.txt")):
        workload = path.name.removeprefix("nsys-").removesuffix("-summary.txt")
        nsys[workload] = parse_nsys_summary(path.read_text(encoding="utf-8"))
    if nsys:
        report["nsys"] = nsys
    return report


def format_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Evidence Summary",
        "",
        "Generated from raw H20 logs by `scripts/evidence_report.py`.",
        "",
    ]
    if "historical" in report:
        lines += [
            "## Historical Reference Rows",
            "",
            "| Scope | Test | Value |",
            "| --- | --- | ---: |",
        ]
        for row in report["historical"]:
            lines.append(
                f"| {row['label']} | {row['test']} | "
                f"{row['mean']:.2f} ± {row['std']:.2f} t/s |")
        lines.append("")
    lines += [
        "## Operator",
        "",
        "| Shape | Baseline | Best variant | Best median | Speedup |",
        "| --- | ---: | --- | ---: | ---: |",
    ]
    for shape in sorted(report["operator"]):
        row = report["operator"][shape]
        lines.append(
            f"| {shape} | {row['baseline_ms']:.4f} ms | {row['best_variant']} | "
            f"{row['best_ms']:.4f} ms | {row['best_speedup']:.2f}x |")
    lines += [
        "",
        "## Runtime Graph",
        "",
        "| Workload | Eager | Graph | Event speedup | Wall speedup | Max abs |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in report["runtime"].items():
        lines.append(
            f"| {name} | {row['eager_ms']:.4f} ms | {row['graph_ms']:.4f} ms | "
            f"{row['event_speedup']:.3f}x | {row['wall_speedup']:.3f}x | "
            f"{row['max_abs']:g} |")
    scheduler = report["scheduler"]
    compute8 = scheduler["compute"][8]
    io8 = scheduler["pinned_io"][8]
    burst8 = scheduler["burst"][8]
    loop1 = scheduler["open_loop_concurrency"][1]
    loop2 = scheduler["open_loop_concurrency"][2]
    lines += [
        "",
        "## Scheduler",
        "",
        f"- Compute-only 8 requests: {compute8['concurrent_rps']:.1f} req/s, "
        f"{compute8['speedup']:.3f}x over sequential.",
        f"- Pinned I/O 8 requests: {io8['concurrent_rps']:.1f} req/s, "
        f"{io8['speedup']:.3f}x over sequential.",
        f"- 64-job burst, 8 slots: {burst8['throughput_rps']:.1f} req/s, "
        f"p95 {burst8['p95_ms']:.4f} ms, {burst8['speedup']:.3f}x speedup.",
        f"- Open loop at 20k offered req/s: 1 slot {loop1['achieved_rps']:.1f} req/s "
        f"(queue {loop1['max_queue']:g}), 2 slots {loop2['achieved_rps']:.1f} req/s "
        f"(queue {loop2['max_queue']:g}).",
    ]
    if "nsys" in report:
        lines += [
            "",
            "## Nsight Systems",
            "",
            "| Workload | cudaLaunchKernel | cudaGraphLaunch | GEMV kernels | Reduce kernels |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for name, row in report["nsys"].items():
            lines.append(
                f"| {name} | {row['api_calls']['cudaLaunchKernel']} | "
                f"{row['api_calls']['graph_launch']} | "
                f"{row['kernel_instances']['gemv']} | "
                f"{row['kernel_instances']['reduce']} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "cuda-lab" / "results",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "reference-raw-lines.md",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = build_report(args.results, args.history)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_markdown(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
