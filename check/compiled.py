#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit benchmark/compiled/results.json and recompute the tables using the standard library."""

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta
from functools import cache
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
import validate as reference
from validate import require

NAMES = ("boros", "candle", "aten", "python", "aten_reuse", "python_reuse")
SHAPES = ((4, 3, 2), (32, 16, 8))
LIBRARIES = {"libtorch.so", "libtorch_cpu.so", "libc10.so"}
FLAGS = ["-std=c++20", "-O3", "-ffp-contract=off", "-fno-fast-math", "-DNDEBUG"]
MATMUL = {f"matmul_{m}x{k}x{n}": runs for m, k, n, runs in reference.SHAPES}
TRAIN = {"training_4x3x2": 20, "training_32x16x8": 20}
AUTO = {"autodiff_4x3x2": 20, "autodiff_32x16x8": 20}


def check_builds(builds, binaries, libraries):
    require(set(builds) == {"boros", "candle", "aten"}, "wrong build targets")
    for target, binary in (("boros", "optimized"), ("candle", "candle"), ("aten", "aten")):
        build = builds[target]
        reference.digest_ok(build["binary_sha256"], target)
        if binaries:
            require(
                reference.sha(binaries / binary) == build["binary_sha256"],
                f"binary changed for {target}",
            )
        if target == "aten":
            files = ["benchmark/compiled/" + name for name in ("aten.cpp", "run.py", "run.sh")]
        else:
            files = reference.source_paths(binary)
        require(
            build["source_sha256"] == {f: reference.sha(ROOT / f) for f in files},
            f"source mismatch for {target}",
        )

    boros = builds["boros"]
    require(
        boros["mode"] == "optimized" and boros["unproved"] is True and boros["strict"] is True,
        "expected a strict unproved optimized build",
    )
    require(
        boros["rattle_revision"] == (ROOT / "RATTLE_REVISION").read_text().strip()
        and boros["compiler_sha256"] == (ROOT / "RATTLE_COMPILER.sha256").read_text().split()[0],
        "wrong Rattle pins",
    )
    lock = tomllib.loads((ROOT / "benchmark/candle/Cargo.lock").read_text())
    candle = next(p for p in lock["package"] if p["name"] == "candle-core")
    require(
        builds["candle"]["version"] == candle["version"]
        and builds["candle"]["profile"] == "release" and builds["candle"]["rustc_version"],
        "wrong Candle version or profile",
    )
    aten = builds["aten"]
    require(
        aten["flags"] == FLAGS and aten["g++"] and aten["cxx11_abi"] in (0, 1),
        "unexpected C++ build",
    )
    require(set(aten["library_sha256"]) == LIBRARIES, "wrong ATen library list")
    for name, recorded in aten["library_sha256"].items():
        reference.digest_ok(recorded, name)
        if libraries:
            with (libraries / name).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            require(recorded == actual, f"loaded library differs for {name}")


@cache
def references():
    # The independent reference module performs each reduction in scalar order.
    refs = {}
    for m, k, n, _ in reference.SHAPES:
        x = [(i % 19 - 9) / 8.0 for i in range(m * k)]
        y = [(i % 13 - 6) / 8.0 for i in range(k * n)]
        refs[f"matmul_{m}x{k}x{n}"] = reference.product(m, k, n, x, y)
    for shape in SHAPES:
        before, after, final = reference.calculate_training(shape, *reference.training_data(shape))
        require(0 <= after < before, "reference training failed")
        for method in ("training", "autodiff"):
            refs[method + "_" + "x".join(map(str, shape))] = final
    return refs


def check_outputs(record):
    refs = references()
    require(
        record["reference_sha256"] == {name: reference.output_sha(v) for name, v in refs.items()},
        "independent reference digest mismatch",
    )
    params = record["aten_parameters"]
    require(set(params) == {"aten", "aten_reuse"}, "missing C++ parameters")
    for name, fitted in params.items():
        require(set(fitted) == set(TRAIN if name == "aten_reuse" else TRAIN | AUTO), "missing fit")
        for task, actual in fitted.items():
            expected = refs[task]
            require(len(actual) == len(expected), f"wrong parameter count for {task}")
            for i, (x, y) in enumerate(zip(actual, expected)):
                require(
                    type(x) in (float, int) and math.isfinite(x)
                    and math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-11),
                    f"wrong {name} parameter {i} for {task}",
                )


def check_schedule(schedule):
    require(len(schedule) >= 12 and len(schedule) % 12 == 0, "unbalanced round count")
    positions = Counter()
    consecutive = Counter()
    for i, step in enumerate(schedule):
        order = step["order"]
        require(
            order == [NAMES[(j + i) % 6] for j in (0, 1, 5, 2, 4, 3)]
            and step["reverse"] is bool((i + i // 6) % 2),
            "unexpected schedule",
        )
        for j, name in enumerate(order):
            positions[(name, j, step["reverse"])] += 1
        consecutive.update(zip(order, order[1:]))
    require(
        len(positions) == 72 and set(positions.values()) == {len(schedule) // 12},
        "unbalanced positions or directions",
    )
    require(
        len(consecutive) == 30 and set(consecutive.values()) == {len(schedule) // 6},
        "unbalanced adjacent pairs",
    )


def check_timings(blocks, rounds):
    require(set(blocks) == set(NAMES), "wrong target list")
    for name, target in blocks.items():
        jobs = TRAIN if name.endswith("_reuse") else TRAIN | AUTO | MATMUL
        if name == "boros":
            for prefix in ("simd_", "checked_", "checked_simd_"):
                jobs.update({prefix + task: runs for task, runs in MATMUL.items()})
        require(set(target) == set(jobs), f"missing workload for {name}")
        for workload, times in target.items():
            require(len(times) == rounds, f"wrong number of samples for {workload}")
            for ns, calls in times:
                require(
                    type(ns) is int and type(calls) is int and ns >= 50_000_000 and calls > 0,
                    "invalid timing block",
                )
                multiple, remainder = divmod(calls, jobs[workload])
                require(
                    remainder == 0 and multiple & (multiple - 1) == 0,
                    "invalid block calibration",
                )


def audit(record, binaries=None, libraries=None):
    require(record["format"] == 1, "unexpected record format")
    require(datetime.fromisoformat(record["utc"]).utcoffset() == timedelta(), "expected UTC")
    require(record["machine"] == "x86_64" and record["dtype"] == "binary64", "wrong machine or dtype")
    require(
        len(record["affinity"]) == 1 and type(record["affinity"][0]) is int
        and record["affinity"][0] >= 0 and record["torch_threads"] == [1, 1]
        and record["thread_environment"] == dict.fromkeys(reference.THREAD_VARS, "1")
        and record["pools"] and all(p["threads"] == 1 and p["api"] for p in record["pools"]),
        "single-thread controls changed",
    )
    for key in ("python", "linux", "cpu_model", "torch", "threadpoolctl"):
        require(isinstance(record[key], str) and record[key], f"missing {key}")
    require(
        record["steps"] == 20 and record["rate"] == 0.001 and record["warmups"] == 10
        and record["minimum_block_ns"] == 50_000_000 and record["rel_tol"] == 1e-10
        and record["abs_tol"] == 1e-11,
        "benchmark settings changed",
    )
    check_builds(record["builds"], binaries, libraries)
    check_outputs(record)
    check_schedule(record["schedule"])
    check_timings(record["blocks_ns_calls"], len(record["schedule"]))


def negative_controls(record):
    for path, bad, expected in (
        (("builds", "boros", "unproved"), False, "strict unproved"),
        (("builds", "aten", "source_sha256"), {}, "source mismatch"),
        (("torch_threads", 0), 2, "single-thread"),
        (("schedule", 2, "reverse"), True, "unexpected schedule"),
        (("blocks_ns_calls", "aten", "matmul_64x64x64", 0, 0), 1, "timing block"),
        (("blocks_ns_calls", "boros", "training_32x16x8", 0, 1), 60, "block calibration"),
        (("aten_parameters", "aten_reuse", "training_32x16x8", 135), 0.5, "parameter 135"),
        (("reference_sha256", "matmul_13x17x11"), "0" * 64, "reference digest mismatch"),
    ):
        trial = deepcopy(record)
        parent = trial
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = bad
        try:
            audit(trial)
        except ValueError as error:
            require(expected in str(error), f"unexpected rejection for {path}")
        else:
            raise ValueError(f"accepted altered {path}")


def report(blocks):
    print("Median microseconds [first, third quartile]")
    for job in TRAIN | AUTO | MATMUL:
        print(job)
        samples = {}
        for name in NAMES:
            method = "checked_simd_" + job if name == "boros" and job in MATMUL else job
            if method not in blocks[name]:
                continue
            values = [ns / calls / 1000 for ns, calls in blocks[name][method]]
            samples[name] = values
            lo, mid, hi = statistics.quantiles(values, n=4, method="inclusive")
            print(f"  {name:<13} {mid:8.2f} [{lo:.2f}, {hi:.2f}]")
        boros = samples.pop("boros")
        peer = min(samples, key=lambda name: statistics.median(samples[name]))
        ratio = statistics.median(samples[peer]) / statistics.median(boros)
        paired = [min(times) / b for b, *times in zip(boros, *samples.values(), strict=True)]
        wins = sum(x >= 1.5 for x in paired)
        print(f"  {peer} / Boros medians = {ratio:.3f}x")
        print(f"  Boros reached 1.5x throughput vs every peer in {wins}/{len(paired)} rounds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=ROOT / "benchmark/compiled/results.json")
    parser.add_argument("--binaries", type=Path, help="directory with optimized, candle and aten")
    parser.add_argument("--libraries", type=Path, help="PyTorch wheel's torch/lib directory")
    args = parser.parse_args()
    try:
        record = json.loads(args.path.read_text())
        audit(record, args.binaries, args.libraries)
        negative_controls(record)
    except (OSError, ValueError, TypeError, IndexError, KeyError, OverflowError) as error:
        sys.exit(f"compiled benchmark validation failed: {error}")
    report(record["blocks_ns_calls"])
    maximum = max(
        abs(x - y)
        for target in record["aten_parameters"].values()
        for task, final in target.items()
        for x, y in zip(final, references()[task], strict=True)
    )
    print(f"Maximum absolute C++ parameter error: {maximum:.4g}")
    print(f"Checked {len(record['schedule'])} rounds, sources, references and 8 negative controls.")
    if args.binaries:
        print("Matched all three executable hashes.")
    if args.libraries:
        print("Matched all three PyTorch shared library hashes.")
    print("The record cannot establish host authenticity or formal proof coverage.")


if __name__ == "__main__":
    main()
