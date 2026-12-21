#!/usr/bin/env python3
"""Independently audit a stored full benchmark record (no external packages)."""

import argparse
import hashlib
import json
import math
import re
import struct
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHAPES = [(13, 17, 11, 100), (32, 32, 32, 40), (64, 64, 64, 10)]
TARGETS = {"boros_optimized", "boros_baseline", "candle", "numpy", "pytorch", "native_c"}
THREAD_VARS = {
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "RAYON_NUM_THREADS",
}
HEX = re.compile(r"^[0-9a-f]{64}$")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest_ok(value, label):
    require(
        isinstance(value, str) and HEX.fullmatch(value) is not None,
        f"{label}: expected a 64-digit lowercase SHA-256",
    )


def same_number(actual, expected, label):
    require(
        isinstance(actual, (int, float)) and not isinstance(actual, bool) and math.isfinite(actual),
        f"{label}: not a finite number",
    )
    require(
        math.isclose(actual, expected, rel_tol=1e-13, abs_tol=1e-13),
        f"{label}: {actual!r} != {expected!r}",
    )


def source_paths(mode):
    paths = ["benchmark/manifest.py", "benchmark/compare.py", "benchmark/run.sh"]
    if mode == "candle":
        paths += [
            "benchmark/candle/" + n for n in ("Cargo.toml", "Cargo.lock", "src/main.rs", "build.sh")
        ]
    else:
        paths += [
            "benchmark/src/main.rt",
            "benchmark/build.sh",
            "scripts/build-crate.sh",
            "scripts/check-rattle.sh",
            "RATTLE_REVISION",
            "RATTLE_COMPILER.sha256",
        ]
        for folder in ("rattle/linalg/src", "rattle/checkpoint/src", "rattle/kernel/src", "rattle/nn/src"):
            paths += [str(p.relative_to(ROOT)) for p in sorted((ROOT / folder).rglob("*.rt"))]
    return paths


def product(m, k, n, a, b):
    out = []
    for row in range(m):
        for col in range(n):
            acc = 0.0
            for t in range(k):
                acc += a[row * k + t] * b[t * n + col]
            out.append(acc)
    return out


def training_data(shape):
    if shape == (4, 3, 2):
        return (
            [1.0, -2.0, 0.5, 0.25, 1.0, -1.0, -0.5, 0.75, 2.0, 1.25, -0.25, 0.75],
            [1.0, -1.0, 0.5, 0.25, -0.75, 1.5, 0.125, -0.5],
            [0.125, -0.25, 0.375, 0.5, -0.125, 0.25],
            [0.0625, -0.125],
        )
    m, k, n = shape
    return (
        [((i % 19) - 9) / 8.0 for i in range(m * k)],
        [((i % 13) - 6) / 8.0 for i in range(m * n)],
        [0.0] * (k * n),
        [0.0] * n,
    )


def calculate_training(shape, x, y, weights, bias):
    m, k, n = shape

    def sse(w, b):
        p = product(m, k, n, x, w)
        return sum((v + b[i % n] - y[i]) ** 2 for i, v in enumerate(p))

    w, b = list(weights), list(bias)
    before = sse(w, b)
    xt = [x[i * k + j] for j in range(k) for i in range(m)]
    for _ in range(20):
        pred = product(m, k, n, x, w)
        err = [v + b[i % n] - y[i] for i, v in enumerate(pred)]
        dw = product(k, m, n, xt, err)
        db = product(1, m, n, [1.0] * m, err)
        w = [v - 0.001 * (g + g) for v, g in zip(w, dw)]
        b = [v - 0.001 * (g + g) for v, g in zip(b, db)]
    return before, sse(w, b), w + b


def output_sha(values):
    return hashlib.sha256(struct.pack(f"<{len(values)}d", *values)).hexdigest()


def audit(record):
    require(record["format_version"] == 1, "unsupported format_version")
    samples = record["samples"]
    require(type(samples) is int and samples >= 1, "samples must be a positive integer")
    require(record["dtype"] == "binary64" and record["device"] == "cpu", "expected CPU binary64")
    require(
        record["threads"] == 1
        and type(record["cpu"]) is int
        and record["cpu"] >= 0
        and record["affinity"] == [record["cpu"]],
        "expected one pinned logical CPU and one thread",
    )
    require(record["pytorch_threads"] == [1, 1], "PyTorch thread counts must both equal one")
    require(
        set(record["thread_environment"]) == THREAD_VARS
        and all(v == "1" for v in record["thread_environment"].values()),
        "thread environment must set all six variables to one",
    )
    pools = record["threadpools"]
    require(
        isinstance(pools, list) and len(pools) > 0 and all(p["num_threads"] == 1 for p in pools),
        "threadpool records must exist and report one thread",
    )
    require(
        record["warmups"] == 10 and record["minimum_block_ns"] == 50_000_000,
        "unexpected warmup or minimum block length",
    )
    require(
        record["matmul_m_k_n_initial_calls"] == [list(s) for s in SHAPES],
        "unexpected matmul shapes or initial call counts",
    )
    require(
        record["training"]["rate"] == 0.001
        and record["training"]["steps"] == 20
        and record["training"]["initial_runs"] == 20,
        "unexpected training schedule",
    )
    for field in ("cpu_model", "platform", "python", "numpy", "pytorch", "threadpoolctl"):
        require(
            isinstance(record[field], str) and bool(record[field]),
            f"missing {field} version or metadata",
        )
    require(
        set(record["measurements"]) == TARGETS and set(record["blocks_ns_calls"]) == TARGETS,
        "expected all six measurement targets",
    )
    require(
        set(record["builds"]) == {"boros_optimized", "boros_baseline", "candle", "native_c"},
        "expected all four native build manifests",
    )
    revision = (ROOT / "RATTLE_REVISION").read_text().strip()
    pinned = (ROOT / "RATTLE_COMPILER.sha256").read_text().split()[0]
    digest_ok(pinned, "pinned compiler")
    builds = record["builds"]
    for target, mode in [
        ("boros_optimized", "optimized"),
        ("boros_baseline", "baseline"),
        ("candle", "candle"),
    ]:
        manifest = builds[target]
        require(manifest["mode"] == mode, f"{target}: wrong build mode")
        digest_ok(manifest["binary_sha256"], target + " binary")
        sources = manifest["source_sha256"]
        require(
            isinstance(sources, dict) and set(sources) == set(source_paths(mode)),
            f"{target}: unexpected source list",
        )
        for path, recorded_hash in sources.items():
            digest_ok(recorded_hash, f"{target} {path}")
            require(sha(ROOT / path) == recorded_hash, f"{target}: source changed: {path}")
        if mode != "candle":
            require(
                manifest["unproved"] is True and manifest["strict"] is True,
                f"{target}: not a strict unproved build",
            )
            require(
                manifest["compiler_sha256"] == pinned and manifest["rattle_revision"] == revision,
                f"{target}: toolchain pin mismatch",
            )
        else:
            lock = tomllib.loads((ROOT / "benchmark/candle/Cargo.lock").read_text())
            version = next(p["version"] for p in lock["package"] if p["name"] == "candle-core")
            require(
                manifest["version"] == version and manifest["profile"] == "release",
                "Candle version/profile mismatch",
            )
            require(
                all(
                    isinstance(manifest[k], str) and manifest[k]
                    for k in ("rustc", "cargo", "rustc_host")
                ),
                "Candle compiler metadata missing",
            )
    c = builds["native_c"]
    digest_ok(c["binary_sha256"], "native C binary")
    digest_ok(c["source_sha256"], "native C source")
    require(c["source_sha256"] == sha(ROOT / "benchmark/native.c"), "native C source changed")
    require(
        c["flags"] == ["-O3", "-ffp-contract=off", "-std=c11"] and c["compiler"] and c["version"],
        "native C compiler flags or metadata mismatch",
    )
    references = {}
    for m, k, n, _ in SHAPES:
        a = [((i % 19) - 9) / 8.0 for i in range(m * k)]
        b = [((i % 13) - 6) / 8.0 for i in range(k * n)]
        references[f"matmul_{m}x{k}x{n}"] = product(m, k, n, a, b)
    batches = record["training"]["batches"]
    require(len(batches) == 2, "expected two training batches")
    for batch, shape in zip(batches, [(4, 3, 2), (32, 16, 8)]):
        require(batch["shape"] == list(shape), f"unexpected batch shape {batch['shape']}")
        x, y, w, b = training_data(shape)
        require(
            (batch["x"], batch["y"], batch["weights"], batch["bias"]) == (x, y, w, b),
            f"{shape}: inputs or initial parameters differ",
        )
        before, after, final = calculate_training(shape, x, y, w, b)
        same_number(batch["sse_before"], before, f"{shape} initial SSE")
        same_number(batch["sse_after"], after, f"{shape} final SSE")
        require(0 <= after < before, f"{shape}: SSE did not decrease")
        require(
            len(batch["final_weights_and_bias"]) == len(final),
            f"{shape}: final parameter length mismatch",
        )
        for i, (a, e) in enumerate(zip(batch["final_weights_and_bias"], final)):
            same_number(a, e, f"{shape} final parameter {i}")
        suffix = "x".join(map(str, shape))
        references["training_" + suffix] = final
        references["autodiff_" + suffix] = final
    correctness = record["correctness"]
    require(
        correctness["rel_tol"] == 1e-10 and correctness["abs_tol"] == 1e-11,
        "unexpected correctness tolerances",
    )
    hashes = correctness["reference_f64_le_sha256"]
    require(set(hashes) == set(references), "reference hash workload coverage mismatch")
    for name, values in references.items():
        digest_ok(hashes[name], name + " reference")
        require(hashes[name] == output_sha(values), f"{name}: reference digest mismatch")
    mat = {f"matmul_{m}x{k}x{n}": reps for m, k, n, reps in SHAPES}
    train = {
        prefix + "_" + shape: 20
        for prefix in ("training", "autodiff")
        for shape in ("4x3x2", "32x16x8")
    }
    workloads = {
        "native_c": dict(mat),
        "numpy": dict(mat, **{k: v for k, v in train.items() if k.startswith("training_")}),
        "pytorch": dict(mat, **train),
        "candle": dict(mat, **train),
    }
    for name in ("boros_baseline", "boros_optimized"):
        workloads[name] = dict(mat, **train)
        for prefix in ("simd_", "checked_", "checked_simd_"):
            workloads[name].update({prefix + k: v for k, v in mat.items()})
    for target in TARGETS:
        times, blocks = record["measurements"][target], record["blocks_ns_calls"][target]
        require(
            set(times) == set(workloads[target]) and set(blocks) == set(workloads[target]),
            f"{target}: workload coverage mismatch",
        )
        for name, start in workloads[target].items():
            require(
                len(times[name]) == samples and len(blocks[name]) == samples,
                f"{target}/{name}: sample count mismatch",
            )
            for i, (us, block) in enumerate(zip(times[name], blocks[name])):
                require(
                    isinstance(block, list) and len(block) == 2,
                    f"{target}/{name}/{i}: expected [ns,calls]",
                )
                ns, calls = block
                require(
                    type(ns) is int
                    and type(calls) is int
                    and ns >= 50_000_000
                    and calls > 0
                    and calls % start == 0,
                    f"{target}/{name}/{i}: invalid timing block",
                )
                multiple = calls // start
                require(
                    multiple & (multiple - 1) == 0,
                    f"{target}/{name}/{i}: calls not doubled from initial count",
                )
                same_number(us, ns / calls / 1000, f"{target}/{name}/{i} microseconds")
    order = record["workload_order"]
    require(len(order) == samples, "schedule sample count mismatch")
    first = order[0]["frameworks"]
    require(
        len(first) == 6 and set(first) == TARGETS, "schedule must start with six distinct targets"
    )
    for i, item in enumerate(order):
        rotation = i % 6
        require(
            item["frameworks"] == first[rotation:] + first[:rotation]
            and item["reverse"] is bool(i % 2),
            f"schedule round {i} not rotated/reversed as expected",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", nargs="?", type=Path, default=Path(__file__).resolve().with_name("results.json")
    )
    parser.add_argument(
        "--binaries", type=Path, help="also check the recorded native binaries in this directory"
    )
    args = parser.parse_args()
    try:
        with args.path.open() as stream:
            record = json.load(
                stream,
                parse_constant=lambda value: (_ for _ in ()).throw(
                    ValueError(f"non-finite JSON value {value}")
                ),
            )
        audit(record)
        if args.binaries:
            for target, name in (
                ("boros_optimized", "optimized"),
                ("boros_baseline", "baseline"),
                ("candle", "candle"),
                ("native_c", "native_c"),
            ):
                require(
                    sha(args.binaries / name) == record["builds"][target]["binary_sha256"],
                    f"{name} does not match the recorded binary",
                )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        StopIteration,
        struct.error,
    ) as exc:
        print(f"benchmark validation failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"validated {args.path}: six targets, {record['samples']} samples, provenance, schedule, timings, and independent references"
    )
    if args.binaries:
        print("All four native executables match their recorded digests.")
    else:
        print("Recorded executable digests were not compared with local binaries.")
    print("This audit establishes neither host authenticity nor proof status.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
