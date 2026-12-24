#!/usr/bin/env python3
"""Generate data-driven PNG charts for the static personal homepage."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from evidence_report import build_report


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "site" / "assets"
RESULTS = ROOT / "cuda-lab" / "results"
HISTORY = ROOT / "benchmarks" / "reference-raw-lines.md"

INK = "#18201c"
MUTED = "#5f6b64"
LINE = "#d6ddd7"
TEAL = "#0f766e"
RUST = "#c2410c"
SLATE = "#475569"
PAPER = "#ffffff"


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    runtime = Path(
        "/Users/hym/.cache/codex-runtimes/codex-primary-runtime/dependencies/"
        "native/libreoffice-headless/libreoffice/LibreOfficeDev.app/Contents/"
        "Resources/fonts/truetype"
    )
    candidates = [
        runtime / ("NotoSans-Bold.ttf" if bold else "NotoSans-Regular.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else
             "/System/Library/Fonts/Supplemental/Arial.ttf"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def draw_operator_chart(report: dict) -> None:
    width, height = 1600, 900
    image = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(image)
    title = load_font(44, bold=True)
    subtitle = load_font(25)
    label = load_font(27, bold=True)
    small = load_font(22)
    value = load_font(30, bold=True)

    draw.text((110, 72), "H20 Operator Lab", fill=INK, font=title)
    draw.text(
        (110, 132),
        "Best kernel speedup vs the lab's row-per-thread baseline",
        fill=MUTED,
        font=subtitle,
    )
    draw.line((110, 186, 1490, 186), fill=LINE, width=2)

    order = ["1024x1024", "4096x4096", "11008x4096", "16384x4096"]
    max_speedup = max(report["operator"][shape]["best_speedup"] for shape in order)
    bar_x, bar_w = 420, 820
    for idx, shape in enumerate(order):
        row = report["operator"][shape]
        y = 250 + idx * 140
        draw.text((110, y + 8), shape.replace("x", " × "), fill=INK, font=label)
        draw.text(
            (110, y + 48),
            f"{row['packed_mib']:.2f} MiB packed",
            fill=MUTED,
            font=small,
        )
        draw.rounded_rectangle(
            (bar_x, y, bar_x + bar_w, y + 52), radius=8, fill="#edf2ef")
        usable = int(bar_w * row["best_speedup"] / max_speedup)
        color = RUST if idx == 0 else TEAL
        draw.rounded_rectangle(
            (bar_x, y, bar_x + usable, y + 52), radius=8, fill=color)
        draw.text(
            (bar_x + usable + 20, y - 2),
            f"{row['best_speedup']:.2f}×",
            fill=INK,
            font=value,
        )
        draw.text(
            (bar_x, y + 62),
            f"{row['best_variant']}  ·  {row['best_ms']:.4f} ms",
            fill=MUTED,
            font=small,
        )

    draw.text(
        (110, 836),
        "Source: tracked H20 raw logs · synthetic phase-code GEMV microbenchmark",
        fill=MUTED,
        font=small,
    )
    image.save(ASSETS / "h20-operator.png", optimize=True)


def draw_scale(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int],
               maximum: float, ymax: float, color: str) -> None:
    left, top, right, bottom = box
    grid_font = load_font(19)
    for tick in range(5):
        fraction = tick / 4
        y = int(bottom - fraction * (bottom - top))
        draw.line((left, y, right, y), fill=LINE, width=1)
        draw.text(
            (left - 64, y - 12),
            f"{maximum * fraction:.0f}k",
            fill=MUTED,
            font=grid_font,
        )


def draw_scheduler_chart(report: dict) -> None:
    width, height = 1600, 860
    image = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(image)
    title = load_font(44, bold=True)
    subtitle = load_font(24)
    label = load_font(23, bold=True)
    small = load_font(21)
    value = load_font(22, bold=True)

    draw.text((90, 62), "H20 Shared-Weight Scheduler", fill=INK, font=title)
    draw.text(
        (90, 120),
        "Concurrent throughput and bounded-slot burst tail latency",
        fill=MUTED,
        font=subtitle,
    )
    draw.line((90, 170, 1510, 170), fill=LINE, width=2)

    scheduler = report["scheduler"]
    counts = [1, 2, 4, 8]
    # Left: throughput curves.
    left_box = (170, 270, 760, 660)
    draw_scale(draw, left_box, 35.0, 35.0, TEAL)
    draw.text((170, 210), "Throughput (k req/s)", fill=INK, font=label)
    series = [
        ("compute-only", scheduler["compute"], TEAL),
        ("pinned I/O", scheduler["pinned_io"], RUST),
    ]
    x_positions = [230, 380, 530, 680]
    for name, rows, color in series:
        points = []
        for x, count in zip(x_positions, counts):
            rps = rows[count]["concurrent_rps"] / 1000.0
            y = int(left_box[3] - rps / 35.0 * (left_box[3] - left_box[1]))
            points.append((x, y))
        draw.line(points, fill=color, width=5)
        for point in points:
            draw.ellipse(
                (point[0] - 8, point[1] - 8, point[0] + 8, point[1] + 8),
                fill=color,
            )
        for point in points:
            draw.text(
                (point[0] - 28, point[1] - 38),
                f"{rows[counts[points.index(point)]]['concurrent_rps']/1000:.1f}",
                fill=color,
                font=value,
            )
    draw.text((200, 694), "Legend", fill=INK, font=label)
    draw.line((290, 712, 340, 712), fill=TEAL, width=5)
    draw.text((350, 698), "compute-only", fill=MUTED, font=small)
    draw.line((520, 712, 570, 712), fill=RUST, width=5)
    draw.text((580, 698), "pinned H2D/D2H", fill=MUTED, font=small)

    # Right: burst p95 latency.
    right_box = (970, 270, 1460, 660)
    draw_scale(draw, right_box, 4.0, 4.0, SLATE)
    draw.text((970, 210), "64-job burst p95 (ms)", fill=INK, font=label)
    p95_points = []
    for x, count in zip((1010, 1130, 1250, 1370), counts):
        p95 = scheduler["burst"][count]["p95_ms"]
        y = int(right_box[3] - p95 / 4.0 * (right_box[3] - right_box[1]))
        p95_points.append((x, y))
    draw.line(p95_points, fill=SLATE, width=5)
    for x, point in zip((1010, 1130, 1250, 1370), p95_points):
        draw.ellipse(
            (point[0] - 8, point[1] - 8, point[0] + 8, point[1] + 8),
            fill=SLATE,
        )
        draw.text(
            (point[0] - 26, point[1] - 40),
            f"{scheduler['burst'][counts[(1010,1130,1250,1370).index(x)]]['p95_ms']:.2f}",
            fill=INK,
            font=value,
        )
    for x, count in zip((1010, 1130, 1250, 1370), counts):
        draw.text((x - 22, 680), f"{count} slot" + ("s" if count > 1 else ""),
                  fill=MUTED, font=small)

    draw.text(
        (90, 790),
        "Source: tracked H20 raw logs · shared read-only weights · exact graph/eager output agreement",
        fill=MUTED,
        font=small,
    )
    image.save(ASSETS / "h20-scheduler.png", optimize=True)


def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    report = build_report(RESULTS, HISTORY)
    draw_operator_chart(report)
    draw_scheduler_chart(report)
    print(ASSETS / "h20-operator.png")
    print(ASSETS / "h20-scheduler.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
