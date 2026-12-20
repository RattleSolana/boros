#!/usr/bin/env python3
"""Check and time matched binary64 CPU workloads on one Linux logical CPU."""

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import struct
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from manifest import digest, read_manifest

SHAPES = [(13, 17, 11, 100), (32, 32, 32, 40), (64, 64, 64, 10)]
FLAGS = ["-O3", "-ffp-contract=off", "-std=c11"]
X = [1.0, -2.0, 0.5, 0.25, 1.0, -1.0, -0.5, 0.75, 2.0, 1.25, -0.25, 0.75]
Y = [1.0, -1.0, 0.5, 0.25, -0.75, 1.5, 0.125, -0.5]
W = [0.125, -0.25, 0.375, 0.5, -0.125, 0.25]
BIAS = [0.0625, -0.125]
RATE, STEPS, RUNS, WARMUPS = 0.001, 20, 20, 10
MIN_BLOCK_NS = 50_000_000
REL_TOL, ABS_TOL = 1e-10, 1e-11
# (rows, input features, output features) and row-major X, Y, W, b.
BATCHES = {
    (4, 3, 2): (X, Y, W, BIAS),
    (32, 16, 8): (
        [((i % 19) - 9) / 8.0 for i in range(32 * 16)],
        [((i % 13) - 6) / 8.0 for i in range(32 * 8)],
        [0.0] * (16 * 8),
        [0.0] * 8,
    ),
}


def inputs(m, k, n):
    return (
        [((i % 19) - 9) / 8.0 for i in range(m * k)],
        [((i % 13) - 6) / 8.0 for i in range(k * n)],
    )


def key(m, k, n):
    return f"matmul_{m}x{k}x{n}"


def product(m, k, n, a, b):
    out = []
    for row in range(m):
        for col in range(n):
            acc = 0.0
            for i in range(k):
                acc = acc + a[row * k + i] * b[i * n + col]
            out.append(acc)
    return out


def train_key(name, shape):
    return f"{name}_" + "x".join(map(str, shape))


def reference_training(shape):
    m, k, n = shape
    x, y, w, b = BATCHES[shape]
    xt = [x[i * k + j] for j in range(k) for i in range(m)]
    for _ in range(STEPS):
        predictions = product(m, k, n, x, w)
        err = [v + b[i % n] - y[i] for i, v in enumerate(predictions)]
        dw = product(k, m, n, xt, err)
        db = product(1, m, n, [1.0] * m, err)
        w = [v - RATE * (g + g) for v, g in zip(w, dw)]
        b = [v - RATE * (g + g) for v, g in zip(b, db)]
    return w + b


def loss(shape, weights):
    m, k, n = shape
    x, y, _, _ = BATCHES[shape]
    sums = product(m, k, n, x, weights[: k * n])
    return sum((v + weights[k * n + i % n] - y[i]) ** 2 for i, v in enumerate(sums))


def check(label, actual, expected, *, exact=False):
    if len(actual) != len(expected):
        raise AssertionError(f"{label} returned {len(actual)} elements, expected {len(expected)}")
    for i, (v, ref) in enumerate(zip(actual, expected)):
        if exact:
            matches = struct.pack("<d", v) == struct.pack("<d", ref)
        else:
            matches = math.isclose(v, ref, rel_tol=REL_TOL, abs_tol=ABS_TOL)
        if not math.isfinite(v) or not matches:
            raise AssertionError(f"{label} at index {i} returned {v}, expected {ref}")


def validate_block(name, ns, reps, start):
    multiple, rem = divmod(reps, start)
    if ns < MIN_BLOCK_NS or rem or multiple < 1 or multiple & (multiple - 1):
        raise AssertionError(f"{name} invalid block of {reps} calls over {ns} ns")


def native(binary, label, refs, reverse=False, training=True):
    # Parse each expected result in the exact scheduled order. All native code
    # writes its measurements and the final output outside the timed section.
    boros = label.startswith("boros_")
    schedule = []
    for variant in ["MAT", "SIMD"] if boros else ["MAT"]:
        prefix = "simd_" if variant == "SIMD" else ""
        for m, k, n, reps in SHAPES:
            shape = (m, k, n)
            schedule.append((variant, shape, reps, prefix, key(*shape)))
            if boros:
                schedule.append(("API_" + variant, shape, reps, "checked_" + prefix, key(*shape)))
    if training:
        for shape in BATCHES:
            for tag, name in (("TRAIN", "training"), ("AUTO", "autodiff")):
                schedule.append((tag, shape, RUNS, "", train_key(name, shape)))
    command = [str(binary)]
    if reverse:
        schedule.reverse()
        command.append("--reverse")
    lines = iter(subprocess.check_output(command, text=True, timeout=120).splitlines())
    sample = {}
    for tag, shape, start, prefix, name in schedule:
        header = next(lines).split()
        if header[:-2] != [tag, *map(str, shape)]:
            raise AssertionError(f"{label} unexpected {name} header {header!r}")
        reps, ns = map(int, header[-2:])
        validate_block(name, ns, reps, start)
        expected = refs[name]
        out = [float(next(lines)) for _ in expected]
        check(f"{label} {prefix}{name}", out, expected, exact=boros)
        sample[prefix + name] = (ns, reps)
    if next(lines, None) is not None:
        raise AssertionError(f"{label} emitted additional results")
    return sample


def measure(op, start_reps, expected, label):
    for _ in range(WARMUPS):
        result = op()
    reps = start_reps
    while True:
        start = time.perf_counter_ns()
        for _ in range(reps):
            result = op()
        duration = time.perf_counter_ns() - start
        if duration >= MIN_BLOCK_NS:
            break
        reps *= 2
    arrays = result if isinstance(result, tuple) else (result,)
    output = [float(v) for array in arrays for v in array.reshape(-1).tolist()]
    check(label, output, expected)
    validate_block(label, duration, reps, start_reps)
    return duration, reps


def python_workloads(label, array, refs, torch=None):
    data = []
    for m, k, n, reps in SHAPES:
        a, b = inputs(m, k, n)
        data.append((key(m, k, n), reps, array(a).reshape(m, k), array(b).reshape(k, n)))
    batches = {}
    for shape, (xv, yv, wv, bv) in BATCHES.items():
        m, k, n = shape
        batches[shape] = array(xv).reshape(m, k), array(yv).reshape(m, n), wv, bv

    def initial(shape, wv, bv):
        _, k, n = shape
        if (k, n) == (16, 8):
            if torch:
                return (
                    torch.zeros(k, n, dtype=torch.float64),
                    torch.zeros(1, n, dtype=torch.float64),
                )
            import numpy as np

            return np.zeros((k, n), dtype=np.float64), np.zeros((1, n), dtype=np.float64)
        return array(wv).reshape(k, n), array(bv).reshape(1, n)

    def manual(shape, x, y, wv, bv):
        w, b = initial(shape, wv, bv)
        for _ in range(STEPS):
            err = x @ w + b - y
            db = err.sum(dim=0, keepdim=True) if torch else err.sum(axis=0, keepdims=True)
            w = w - RATE * (2 * (x.T @ err))
            b = b - RATE * (2 * db)
        return w, b

    def autograd(shape, x, y, wv, bv):
        w, b = initial(shape, wv, bv)
        w.requires_grad_()
        b.requires_grad_()
        for _ in range(STEPS):
            loss = ((x @ w + b - y) ** 2).sum()
            dw, db = torch.autograd.grad(loss, (w, b))
            with torch.no_grad():
                w = (w - RATE * dw).requires_grad_()
                b = (b - RATE * db).requires_grad_()
        return w.detach(), b.detach()

    schedule = []
    for name, reps, a, b in data:
        schedule.append((name, lambda a=a, b=b: a @ b, reps))
    for shape, batch in batches.items():
        schedule.append(
            (train_key("training", shape), lambda s=shape, b=batch: manual(s, *b), RUNS)
        )
        if torch:
            schedule.append(
                (train_key("autodiff", shape), lambda s=shape, b=batch: autograd(s, *b), RUNS)
            )

    def run(reverse):
        return {
            name: measure(op, reps, refs[name], f"{label} {name}")
            for name, op, reps in (reversed(schedule) if reverse else schedule)
        }

    return run


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--build-mode", required=True, choices=["baseline", "optimized"])
    parser.add_argument("--also-baseline", type=Path, help="second Boros build in the same run")
    parser.add_argument("--candle", type=Path, help="binary built by benchmark/candle/build.sh")
    parser.add_argument(
        "--require-all", action="store_true", help="fail if any framework is missing"
    )
    parser.add_argument("--samples", type=int, default=18)
    parser.add_argument("--cpu", type=int, help="default is the first available logical CPU")
    parser.add_argument("--json", type=Path, default=Path("results.json"))
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if args.also_baseline and args.build_mode != "optimized":
        parser.error("--also-baseline requires an optimized primary binary")
    allowed = os.sched_getaffinity(0)
    if args.cpu is None:
        args.cpu = min(allowed)
    if args.cpu not in allowed:
        parser.error(f"CPU {args.cpu} is outside the affinity mask {sorted(allowed)}")
    os.sched_setaffinity(0, {args.cpu})
    return args


def main():
    args = parse_args()
    thread_vars = (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "RAYON_NUM_THREADS",
    )
    for var in thread_vars:
        os.environ[var] = "1"
    # Set affinity and thread counts before loading any numerical library.
    import numpy as np

    try:
        import torch
    except ImportError:
        torch = None
    if torch:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

    refs = {key(m, k, n): product(m, k, n, *inputs(m, k, n)) for m, k, n, _ in SHAPES}
    for shape in BATCHES:
        refs[train_key("training", shape)] = refs[train_key("autodiff", shape)] = (
            reference_training(shape)
        )
    for shape, (_, _, w, b) in BATCHES.items():
        before = loss(shape, w + b)
        after = loss(shape, refs[train_key("training", shape)])
        if not math.isfinite(before) or not 0 <= after < before:
            raise AssertionError(f"{shape} did not reduce SSE from {before} to {after}")
    cpu_info = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        platform.processor(),
    )
    builds = {}
    runners = {}
    for mode, path in [
        (args.build_mode, args.binary),
        ("baseline", args.also_baseline),
        ("candle", args.candle),
    ]:
        if not path:
            continue
        label = mode if mode == "candle" else "boros_" + mode
        builds[label] = read_manifest(path, mode)
        if args.require_all and mode != "candle" and not builds[label]["strict"]:
            raise ValueError("Build Boros with BOROS_STRICT_TOOLCHAIN=1 for the full comparison")
        runners[label] = lambda reverse, p=path.resolve(), name=label: native(
            p, name, refs, reverse
        )
    runners["numpy"] = python_workloads("NumPy", lambda v: np.array(v, dtype=np.float64), refs)
    if torch:

        def make(v):
            return torch.tensor(v, dtype=torch.float64, device="cpu")

        runners["pytorch"] = python_workloads("PyTorch", make, refs, torch)

    compiler = shutil.which("cc")
    with tempfile.TemporaryDirectory(prefix="boros-native-bench-") as tmp:
        if compiler:
            source = Path(__file__).resolve().with_name("native.c")
            binary = Path(tmp) / "control"
            subprocess.run([compiler, *FLAGS, str(source), "-o", str(binary)], check=True)
            builds["native_c"] = {
                "compiler": Path(compiler).name,
                "version": subprocess.check_output([compiler, "--version"], text=True).splitlines()[
                    0
                ],
                "flags": FLAGS,
                "source_sha256": digest(source),
                "binary_sha256": digest(binary),
            }
            runners["native_c"] = lambda reverse: native(binary, "C", refs, reverse, training=False)
        missing = {
            "pytorch",
            "candle",
            "native_c",
            "boros_baseline",
            "boros_optimized",
        } - runners.keys()
        if missing:
            message = "Missing comparisons: " + ", ".join(sorted(missing))
            if args.require_all:
                raise SystemExit(message)
            print(message)
        try:
            import threadpoolctl
        except ImportError:
            if args.require_all:
                raise SystemExit("Install threadpoolctl for the full benchmark") from None
            pools = None
        else:
            pools = [
                {k: v for k, v in pool.items() if k != "filepath"}
                for pool in threadpoolctl.threadpool_info()
            ]
            if any(p["num_threads"] != 1 for p in pools):
                raise RuntimeError(f"Expected one thread per native library, found {pools}")
        results = {name: {} for name in runners}
        blocks = {name: {} for name in runners}
        orders = []
        names = list(runners)
        for i in range(args.samples):
            start = i % len(names)
            order = names[start:] + names[:start]
            reverse = bool(i % 2)
            orders.append({"frameworks": order, "reverse": reverse})
            for name in order:
                sample = runners[name](reverse)
                for workload, (ns, reps) in sample.items():
                    results[name].setdefault(workload, []).append(ns / reps / 1000)
                    blocks[name].setdefault(workload, []).append([ns, reps])
            print(f"Checked round {i + 1}/{args.samples}", flush=True)

    record = {
        "format_version": 1,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "units": "microseconds per matmul or complete 20-step training run",
        "samples": args.samples,
        "warmups": WARMUPS,
        "dtype": "binary64",
        "device": "cpu",
        "cpu": args.cpu,
        "cpu_model": cpu_info,
        "affinity": sorted(os.sched_getaffinity(0)),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pytorch": torch.__version__ if torch else None,
        "threads": 1,
        "threadpools": pools,
        "threadpoolctl": threadpoolctl.__version__ if pools is not None else None,
        "pytorch_threads": [torch.get_num_threads(), torch.get_num_interop_threads()]
        if torch
        else None,
        "thread_environment": {var: os.environ[var] for var in thread_vars},
        "minimum_block_ns": MIN_BLOCK_NS,
        "workload_order": orders,
        "matmul_m_k_n_initial_calls": SHAPES,
        "training": {
            "rate": RATE,
            "steps": STEPS,
            "initial_runs": RUNS,
            "batches": [
                {
                    "shape": list(shape),
                    "x": x,
                    "y": y,
                    "weights": w,
                    "sse_before": loss(shape, w + b),
                    "sse_after": loss(shape, refs[train_key("training", shape)]),
                    "bias": b,
                    "final_weights_and_bias": refs[train_key("training", shape)],
                }
                for shape, (x, y, w, b) in BATCHES.items()
            ],
        },
        "correctness": {
            "rel_tol": REL_TOL,
            "abs_tol": ABS_TOL,
            "checked": "every final entry per sample, exact binary64 bits for Boros, tolerances for other implementations",
            "reference_f64_le_sha256": {
                name: hashlib.sha256(struct.pack(f"<{len(out)}d", *out)).hexdigest()
                for name, out in refs.items()
            },
        },
        "builds": builds,
        "measurements": results,
        "blocks_ns_calls": blocks,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    for framework, workloads in results.items():
        for workload, samples in workloads.items():
            print(
                f"{framework:16s} {workload:19s} median {statistics.median(samples):9.3f} us, "
                f"range [{min(samples):.3f}, {max(samples):.3f}]"
            )
    print(f"Raw results in {args.json}")


if __name__ == "__main__":
    main()
