#!/usr/bin/env python3
"""Parse llama-bench Markdown tables into normalized rows."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path


NUMBER_PAIR = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(?:\+/-|±)\s*([0-9]+(?:\.[0-9]+)?)\s*$"
)


@dataclass(frozen=True)
class BenchRow:
    source: str
    model: str
    size: str
    params: str
    backend: str
    ngl: str
    test: str
    mean: float
    std: float


def parse_speed(cell: str) -> tuple[float, float] | None:
    match = NUMBER_PAIR.match(cell)
    if not match:
        return None
    return float(match.group(1)), float(match.group(2))


def parse_lines(lines: list[str], source: str) -> list[BenchRow]:
    rows: list[BenchRow] = []
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("|") or not stripped.endswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) != 7:
            continue
        speed = parse_speed(cells[6])
        if speed is None:
            continue
        rows.append(
            BenchRow(
                source=source,
                model=cells[0],
                size=cells[1],
                params=cells[2],
                backend=cells[3],
                ngl=cells[4],
                test=cells[5],
                mean=speed[0],
                std=speed[1],
            )
        )
    return rows


def parse_file(path: Path) -> list[BenchRow]:
    return parse_lines(path.read_text(encoding="utf-8").splitlines(), path.name)


def format_markdown(rows: list[BenchRow]) -> str:
    lines = [
        "| source | model | backend | ngl | test | mean t/s | std |",
        "| --- | --- | --- | ---: | --- | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row.source} | {row.model} | {row.backend} | {row.ngl} | "
            f"{row.test} | {row.mean:.2f} | {row.std:.2f} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args()

    rows: list[BenchRow] = []
    for path in args.logs:
        rows.extend(parse_file(path))

    if not rows:
        parser.error("no llama-bench rows found")

    if args.json:
        print(json.dumps([asdict(row) for row in rows], indent=2))
    else:
        print(format_markdown(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
