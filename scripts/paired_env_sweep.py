#!/usr/bin/env python3
"""Run interleaved A/B benchmark trials for Fairy2i environment switches."""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


SPEED_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(?:\+/-|±)\s*([0-9]+(?:\.[0-9]+)?)\s*$")

CLEAR_ENV = (
    "FAIRY2I_CUDA_FORCE_BF16_FALLBACK",
    "FAIRY2I_CUDA_USE_K3_SPMMA",
    "FAIRY2I_CUDA_K3_ROW4",
    "FAIRY2I_CUDA_K3_GPB",
    "FAIRY2I_CUDA_TG_ROW4",
    "FAIRY2I_CUDA_TG_SMEM_CODE4",
    "FAIRY2I_CUDA_USE_TG_MULTI_TOKEN",
    "FAIRY2I_CUDA_TG_SPLITK_K4",
    "FAIRY2I_CUDA_TG_SPLITK_S4",
    "FAIRY2I_CUDA_TG_CODE4_PREFETCH",
    "FAIRY2I_CUDA_TG_STAGE_INTERLEAVE",
    "FAIRY2I_CUDA_TG_L2_PREFETCH",
)

PP_CASES = {
    "pp_default": {},
    "pp_gpb1": {"FAIRY2I_CUDA_K3_GPB": "1"},
    "pp_gpb2": {"FAIRY2I_CUDA_K3_GPB": "2"},
    "pp_gpb4": {"FAIRY2I_CUDA_K3_GPB": "4"},
    "pp_row4": {"FAIRY2I_CUDA_K3_ROW4": "1"},
    "pp_k3_off": {"FAIRY2I_CUDA_USE_K3_SPMMA": "0"},
}

TG_CASES = {
    "tg_default": {},
    "tg_splitk_k4": {"FAIRY2I_CUDA_TG_SPLITK_K4": "1"},
    "tg_splitk_s4": {"FAIRY2I_CUDA_TG_SPLITK_S4": "1"},
    "tg_row4": {"FAIRY2I_CUDA_TG_ROW4": "1"},
    "tg_smem_code4": {"FAIRY2I_CUDA_TG_SMEM_CODE4": "1"},
    "tg_code4_prefetch": {"FAIRY2I_CUDA_TG_CODE4_PREFETCH": "1"},
    "tg_stage_interleave": {"FAIRY2I_CUDA_TG_STAGE_INTERLEAVE": "1"},
    "tg_l2_prefetch": {"FAIRY2I_CUDA_TG_L2_PREFETCH": "1"},
}


@dataclass
class Result:
    case: str
    suite: str
    runs: list[float]
    median: float
    minimum: float
    maximum: float


def parse_speed(output: str) -> float:
    for line in reversed(output.splitlines()):
        if not line.startswith("|") or "fairy2i" not in line:
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != 7:
            continue
        match = SPEED_RE.match(cells[6])
        if match:
            return float(match.group(1))
    raise ValueError("no fairy2i speed row found")


def run_case(
    bench: Path,
    model: Path,
    gpu: str,
    suite: str,
    env_add: dict[str, str],
    reps: int,
) -> float:
    env = os.environ.copy()
    for key in CLEAR_ENV:
        env.pop(key, None)
    env.update(env_add)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    if suite == "pp":
        args = ["-p", "512", "-n", "0", "-r", str(reps)]
    else:
        args = ["-p", "0", "-n", "256", "-r", str(reps)]
    cmd = [str(bench), "-m", str(model), "-ngl", "999", *args]
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise RuntimeError(f"llama-bench failed for env {env_add}")
    return parse_speed(proc.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin_dir", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--suite", choices=["pp", "tg", "both"], default="both")
    parser.add_argument("--cases", nargs="*", help="optional case-name filter")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    bench = args.bin_dir / "llama-bench"
    if not bench.is_file():
        parser.error(f"missing executable: {bench}")
    if not args.model.is_file():
        parser.error(f"missing model: {args.model}")

    case_filter = set(args.cases) if args.cases else None
    suites: list[tuple[str, dict[str, dict[str, str]]]] = []
    if args.suite in ("pp", "both"):
        cases = {k: v for k, v in PP_CASES.items() if case_filter is None or k in case_filter}
        if cases:
            suites.append(("pp", cases))
    if args.suite in ("tg", "both"):
        cases = {k: v for k, v in TG_CASES.items() if case_filter is None or k in case_filter}
        if cases:
            suites.append(("tg", cases))
    if not suites:
        parser.error("no cases selected")

    samples = {
        case: []
        for _, cases in suites
        for case in cases
    }
    for round_idx in range(args.rounds):
        print(f"round {round_idx + 1}/{args.rounds}", flush=True)
        for suite, cases in suites:
            for case, env_add in cases.items():
                speed = run_case(bench, args.model, args.gpu, suite, env_add, args.reps)
                samples[case].append(speed)
                print(f"  {case:20s} {speed:.2f} t/s", flush=True)

    results: list[Result] = []
    for suite, cases in suites:
        for case in cases:
            values = samples[case]
            results.append(
                Result(
                    case=case,
                    suite=suite,
                    runs=values,
                    median=statistics.median(values),
                    minimum=min(values),
                    maximum=max(values),
                )
            )

    print("\nsummary")
    print("| case | median t/s | min t/s | max t/s | runs |")
    print("| --- | ---: | ---: | ---: | --- |")
    for row in results:
        runs = ", ".join(f"{value:.2f}" for value in row.runs)
        print(f"| {row.case} | {row.median:.2f} | {row.minimum:.2f} | {row.maximum:.2f} | {runs} |")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps([asdict(row) for row in results], indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
