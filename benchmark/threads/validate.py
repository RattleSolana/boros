#!/usr/bin/env python3
"""Audit the CPU thread benchmark with ordered binary64 arithmetic and no ML library."""

import argparse
import hashlib
import itertools
import json
import math
import re
import statistics
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BINARY = ROOT / "bazel-bin/benchmark/threads/fit_threads"
TARGET = "//benchmark/threads:fit_threads"
ROUNDS = 12
RATE = 0.001
MIN_RUNS = 4
MIN_NS = 20_000_000
SHAPES = {
    (32, 16, 8): (1, 20, 32, 48, 64, 96, 128, 256),
    (64, 64, 64): (1, 2, 4, 20, 128),
    (64, 64, 128): (1, 2, 20, 128),
}
CASES = [(*shape, steps) for shape, schedule in SHAPES.items() for steps in schedule]
FIELDS = ["round", "cpus", "m", "k", "n", "steps", "mode", "runs", "ns", "checkpoint_sha256"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def manifest():
    files = [
        ".bazelversion", "MODULE.bazel", "MODULE.bazel.lock", "RATTLE_REVISION",
        "RATTLE_COMPILER.sha256", "scripts/check-rattle.sh", "scripts/link-rattle.sh",
        "benchmark/threads/run.py", "benchmark/threads/validate.py",
    ]
    for folder in ("rattle/linalg", "rattle/checkpoint", "rattle/boros", "rattle/parallel", "benchmark/threads"):
        for path in (ROOT / folder).rglob("*"):
            if path.name == "BUILD.bazel" or path.suffix in {".rt", ".antt"}:
                files.append(path.relative_to(ROOT).as_posix())
    return {path: sha((ROOT / path).read_bytes()) for path in sorted(files)}


def method():
    return {
        "target": TARGET,
        "rattle_revision": (ROOT / "RATTLE_REVISION").read_text().strip(),
        "compiler_sha256": (ROOT / "RATTLE_COMPILER.sha256").read_text().split()[0],
        "bazel": (ROOT / ".bazelversion").read_text().strip(),
        "optimization": "O3, no fallback",
        "rounds": ROUNDS,
        "rate": RATE,
        "warmups": 4,
        "minimum_runs": MIN_RUNS,
        "minimum_ns": MIN_NS,
    }


def modes(n):
    return ("whole", "serial", "threads") if n <= 64 else ("serial", "threads")


def plan():
    # Every mode permutation occurs equally often per workload and CPU count.
    for r in range(ROUNDS):
        order = CASES[r:] + CASES[:r]
        for m, k, n, steps in reversed(order) if r % 2 else order:
            i = CASES.index((m, k, n, steps))
            permutations = list(itertools.permutations(modes(n)))
            for cpus in ((1, 2) if (i + r + r // 6) % 2 else (2, 1)):
                for mode in permutations[(r + cpus) % len(permutations)]:
                    yield [r + 1, cpus, m, k, n, steps, mode]


def pack(rows, first, width):
    # One BOROSLN1 model, with its bias row following the weights.
    payload = b"".join(struct.pack(f"<{width}d", *row[first:first + width]) for row in rows)
    return b"BOROSLN1" + bytes([len(rows) - 1, width]) + payload


def references():
    """Fit the unsplit problem even for 128 outputs, preserving both reduction orders."""
    expected = {}
    for (m, k, n), checkpoints in SHAPES.items():
        inputs = [[(((i * k + t) % 19) - 9.0) / 8.0 for t in range(k)] for i in range(m)]
        targets = [[(((i * n + j) % 13) - 6.0) / 8.0 for j in range(n)] for i in range(m)]
        weights = [[0.0] * n for _ in range(k)]
        bias = [0.0] * n
        for step in range(1, max(checkpoints) + 1):
            dw = [[0.0] * n for _ in range(k)]
            db = [0.0] * n
            for x, y in zip(inputs, targets, strict=True):
                dot = [0.0] * n
                for a, w in zip(x, weights, strict=True):
                    dot = [v + a * b for v, b in zip(dot, w, strict=True)]
                err = [(v + b) - t for v, b, t in zip(dot, bias, y, strict=True)]
                db = [v + e for v, e in zip(db, err, strict=True)]
                for t, a in enumerate(x):
                    dw[t] = [v + a * e for v, e in zip(dw[t], err, strict=True)]
            for t in range(k):
                weights[t] = [
                    w - RATE * (g + g) for w, g in zip(weights[t], dw[t], strict=True)
                ]
            bias = [b - RATE * (g + g) for b, g in zip(bias, db, strict=True)]
            if step in checkpoints:
                rows = [*weights, bias]
                require(all(math.isfinite(v) for row in rows for v in row), "Nonfinite reference")
                half = n // 2
                split = pack(rows, 0, half) + pack(rows, half, half)
                for mode in modes(n):
                    expected[m, k, n, step, mode] = pack(rows, 0, n) if mode == "whole" else split
    return expected


def summarize(trials):
    samples = {}
    for _, cpus, m, k, n, steps, mode, runs, ns, _ in trials:
        samples.setdefault((cpus, m, k, n, steps), {}).setdefault(mode, []).append(ns / runs)
    rows = []
    for key, times in sorted(samples.items()):
        med = {name: statistics.median(values) for name, values in times.items()}
        serial = [name for name in times if name != "threads"]
        best = min(med[name] for name in serial)
        wins = sum(
            v < min(times[name][r] for name in serial)
            for r, v in enumerate(times["threads"])
        )
        rows.append({
            "cpus": key[0], "shape": list(key[1:4]), "steps": key[4],
            "median_us": {name: round(value / 1000, 4) for name, value in sorted(med.items())},
            "speedup": round(best / med["threads"], 4),
            "wins": wins,
        })
    return rows


def validate(record, expected):
    require(record["schema"] == 1 and record["fields"] == FIELDS, "Unknown trial format")
    require(record["source_sha256"] == manifest(), "Source hashes differ from this checkout")
    require(record["method"] == method(), "Wrong toolchain, schedule or training settings")
    binary = record["binary_sha256"]
    require(re.fullmatch(r"[0-9a-f]{64}", binary), "Invalid binary hash")
    require(record["verdict_sha256"] == binary, "Binary differs from its verdict")
    host = record["host"]
    require(host["system"] == "Linux" and host["arch"] == "x86_64", "Unsupported host")
    cores = host["cpus"]
    require(len(cores) == 2 and host["allowed_cpu_count"] >= 2, "Missing affinity control")
    for name in ("cpu", "package", "core", "max_khz"):
        require(all(type(c[name]) is int and c[name] >= 0 for c in cores), "Bad CPU identity")
    require(len({c["cpu"] for c in cores}) == 2, "Duplicate CPU number")
    require(len({(c["package"], c["core"]) for c in cores}) == 2, "Same physical core")
    digests = {key: sha(value) for key, value in expected.items()}
    for index, (row, schedule) in enumerate(zip(record["trials"], plan(), strict=True)):
        require(len(row) == len(FIELDS) and row[:7] == schedule, f"Wrong trial order at {index}")
        require(all(type(v) is int for v in row[:6] + row[7:9]), f"Noninteger count at {index}")
        require(row[7] >= MIN_RUNS and row[8] >= MIN_NS, f"Short trial at {index}")
        require(row[7] < row[8] < 30_000_000_000, f"Impossible timing at {index}")
        require(row[9] == digests[tuple(row[2:7])], f"Wrong parameters at {index}")
    require(record["summary"] == summarize(record["trials"]), "Incorrect speedup or medians")


def report(rows):
    print("CPUs     m×k×n  steps     whole   serial   threads  speedup   wins")
    for row in rows:
        t = row["median_us"]
        shape = "×".join(map(str, row["shape"]))
        whole = f"{t['whole']:.2f}" if "whole" in t else "—"
        print(
            f"{row['cpus']:4} {shape:>9} {row['steps']:6} {whole:>9}"
            f" {t['serial']:8.2f} {t['threads']:9.2f}  {row['speedup']:6.3f}×"
            f" {row['wins']:3}/{ROUNDS}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    record = json.loads(args.results.read_text())
    validate(record, references())
    print(f"Checked {len(record['trials'])} trials. Median microseconds per complete fit.")
    report(record["summary"])


if __name__ == "__main__":
    main()
