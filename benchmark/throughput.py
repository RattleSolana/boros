#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Render the one-thread comparison directly from the published training samples."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_bytes())


def speed(rows, method="boros"):
    rows = [dict(r) for r in rows]
    return median(r["torch"] for r in rows) / median(r[method] for r in rows)


def jobs():
    prepared = [row for suffix in ("", "_b", "_c")
                for row in read(f"mnist/transpose{suffix}.json")["rounds"]]
    yield "MNIST", "Prepared inputs", speed(prepared)
    yield "MNIST", "Includes Boros preparation", speed(read("mnist/transpose_fresh.json")["rounds"])
    for case in read("density/results.json")["cases"]:
        yield "Synthetic", f'{case["percent"]}% nonzero inputs', speed(case["rounds"])
    for key, case in read("mlp/worker.json")["cases"].items():
        yield f"{key.title()} MLP", "16 fixed-batch steps", speed(case["rounds_ns"], "boros_repeat")
    for case, label in zip(("cnn", "sequence"), ("CNN", "Transformer"), strict=True):
        batch = read("models/results.json")["cases"][case]
        yield label, "8 changing batches", speed(batch["rounds_ns"], "boros_run")


def chart():
    rows = list(jobs())
    height = 181 + 46 * len(rows)
    center = 640
    items = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" role="img" '
        'aria-labelledby="title detail">',
        '<title id="title">Boros training throughput relative to PyTorch autograd</title>',
        '<desc id="detail">One x86 CPU thread, binary64. '
        + escape(". ".join(f"{label}, {job}, {ratio:.2f} times" for label, job, ratio in rows))
        + '.</desc>',
        f'<rect width="1000" height="{height}" rx="16" fill="#10202c"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#f4f7fa">',
    ]

    def text(x, y, label, size=16, color="#f4f7fa", weight=400, align="start"):
        items.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'text-anchor="{align}" fill="{color}">{escape(label)}</text>')

    quiet, warm, cool = "#b7c6d4", "#fc976d", "#68d8cd"
    text(28, 41, "Boros throughput relative to PyTorch autograd", 26, weight=700)
    text(28, 70, "Intel Core i5-14400   /   1 CPU thread   /   binary64   /   median time per job", 16, quiet)
    text(393, 106, "PyTorch leads", 15, cool, 700)
    text(center, 106, "1×", 16, weight=700, align="middle")
    text(886, 106, "Boros leads", 15, warm, 700, "end")
    for multiple in (-2, -1, 0, 1, 2):
        x = center + 118 * multiple
        color = "#a6b9c8" if multiple == 0 else "#344955"
        items.append(f'<path d="M{x} 118V{height-60}" stroke="{color}" stroke-width="1"/>')
    for i, (model, detail, ratio) in enumerate(rows):
        y = 141 + 46 * i
        color = warm if ratio >= 1 else cool
        edge = center + 118 * math.log2(ratio)
        if not 380 < edge < 900:
            raise ValueError("adjust the shared scale before drawing a wider ratio")
        text(28, y + 6, model, 17, weight=700)
        text(169, y + 6, detail, 15, quiet)
        items.append(f'<rect x="{min(center, edge):.2f}" y="{y-8}" '
                     f'width="{abs(edge-center):.2f}" height="16" rx="3" fill="{color}"/>')
        text(969, y + 6, f"{ratio:.2f}×", 18, color, 700, "end")
    text(28, height - 26, "Throughput ratio  ·  logarithmic scale", 15, quiet)
    for i, tick in enumerate(("0.25×", "0.5×", "1×", "2×", "4×")):
        text(center + 118 * (i - 2), height - 26, tick, 15, quiet, 400, "middle")
    return ("\n".join([*items, "</g>", "</svg>"]) + "\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    dest = HERE / "throughput.svg"
    if parser.parse_args().check:
        if chart() != dest.read_bytes():
            raise SystemExit("chart differs from the archived timings")
    else:
        dest.write_bytes(chart())
