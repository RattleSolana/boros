#!/usr/bin/env python3
"""Regenerate the thread benchmark figure from the independently audited record."""

import argparse
import json
import math
from html import escape
from pathlib import Path

from validate import HERE, ROUNDS, SHAPES, references, require, validate

INK = "#2d2623"
MUTED = "#665957"
DUAL = "#b54524"
SINGLE = "#386579"
GRID = "#ded4ca"


def draw(record):
    summaries = {
        (tuple(r["shape"]), r["steps"], r["cpus"]): r["speedup"]
        for r in record["summary"]
    }
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 675" '
        'width="1200" height="675" role="img" aria-labelledby="title desc">',
        '<title id="title">Boros full-batch Linear training with two output blocks</title>',
        '<desc id="desc">Speed relative to the fastest serial median. The orange line '
        'allows two physical cores. The blue line restricts both threads to one CPU. '
        'The adjoining table gives the measurements.</desc>',
        '<rect width="1200" height="675" fill="#fff9f1"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif">',
    ]

    def label(x, y, text, size=16, color=INK, bold=False, align="start"):
        weight = 700 if bold else 400
        items.append(
            f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{align}">{escape(str(text))}</text>'
        )

    def line(x1, y1, x2, y2, color=GRID, width=1):
        items.append(
            f'<path d="M{x1:.1f} {y1:.1f} L{x2:.1f} {y2:.1f}" '
            f'stroke="{color}" stroke-width="{width}"/>'
        )

    def marker(x, y, color):
        if color == DUAL:
            items.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}"/>')
        else:
            items.append(f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" '
                         f'fill="{color}"/>')

    label(46, 53, "BOROS", 24, DUAL, True)
    label(163, 52, "LINEAR TRAINING   /   CPU", 16, MUTED, True)
    label(45, 113, "When do two threads pay off?", 48, INK, True)
    label(47, 152, "Speedup = fastest serial median ÷ threaded median. Above 1× is faster.", 22)
    label(47, 196, "Rows × inputs × outputs", 18, MUTED)
    for x, color, legend in [(648, DUAL, "Two physical cores"), (935, SINGLE, "One CPU control")]:
        line(x, 189, x + 31, 189, color, 4)
        marker(x + 15, 189, color)
        label(x + 44, 196, legend, 18, color, True)
    line(45, 217, 1155, 217)
    upper = max(2.0, math.ceil(max(summaries.values()) * 2) / 2)
    for i, (shape, steps) in enumerate(SHAPES.items()):
        left = 89 + i * 379
        width = 299
        label(left, 257, " × ".join(map(str, shape)), 24, INK, True)
        speedup = summaries[shape, 128, 2]
        label(left, 288, f"{speedup:.2f}× at 128 steps", 20, DUAL, True)

        def x(step):
            return left + width * math.log2(step) / math.log2(max(steps))

        def y(ratio):
            return 513 - 184 * ratio / upper

        for j in range(int(upper * 2) + 1):
            ratio = j / 2
            color = MUTED if ratio == 1 else GRID
            line(left, y(ratio), left + width, y(ratio), color, 1.5 if ratio == 1 else 1)
            label(left - 10, y(ratio) + 5, f"{ratio:g}×", 14, MUTED, ratio == 1, "end")
        ticks = (1, 20, 64, 256) if max(steps) == 256 else (1, 4, 20, 128)
        for step in ticks:
            label(x(step), 540, step, 15, MUTED, False, "middle")
        for count, color in [(1, SINGLE), (2, DUAL)]:
            points = [(x(step), y(summaries[shape, step, count])) for step in steps]
            coords = " ".join(f"{a:.1f},{b:.1f}" for a, b in points)
            items.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
                         'stroke-width="3.5" stroke-linejoin="round"/>')
            for a, b in points:
                marker(a, b, color)
    label(600, 577, "Full-batch updates per fit  ·  log scale", 17, MUTED, False, "middle")
    line(45, 598, 1155, 598)
    cpu = record["host"]["processor"].replace("(R)", "").replace("(TM)", "")
    label(47, 630, f"{cpu}   /   x86-64 Linux   /   Rattle O3   /   {ROUNDS} rounds", 17, INK, True)
    label(47, 656, "At 128 outputs the serial baseline uses two blocks. Every threaded fit includes thread startup.", 15, MUTED)
    items.extend(["</g>", "</svg>"])
    return "\n".join(items) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=HERE / "results.json")
    parser.add_argument("--check", action="store_true", help="Check the published SVG")
    args = parser.parse_args()
    record = json.loads(args.results.read_text())
    validate(record, references())
    svg = draw(record)
    if args.check:
        require((HERE / "speedup.svg").read_text() == svg, "Rebuild the chart from the results")
    else:
        print(svg, end="")


if __name__ == "__main__":
    main()
