#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compile standalone ATen and retime matched native and Python CPU workloads."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
import compare as suite
from manifest import digest, read_manifest

TARGETS = ("boros", "candle", "aten", "python", "aten_reuse", "python_reuse")
THREADS = {
    key: "1"
    for key in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "RAYON_NUM_THREADS",
    )
}
FLAGS = ["-std=c++20", "-O3", "-ffp-contract=off", "-fno-fast-math", "-DNDEBUG"]


def plan(i):
    # Each 6-round block balances both position and immediate predecessor.
    names = [TARGETS[(i + j) % 6] for j in (0, 1, 5, 2, 4, 3)]
    return {"order": names, "reverse": bool((i + i // 6) % 2)}


def native_builds(out, torch):
    boros = read_manifest(out / "optimized", "optimized")
    candle = read_manifest(out / "candle", "candle")
    if not (boros["unproved"] and boros["strict"]):
        raise ValueError("Expected an unproved Boros build with strict toolchain checks")
    if candle["rustflags"] or candle["profile"] != "release":
        raise ValueError("Expected release Candle without custom Rust flags")
    # Keep versions and digests, dropping raw toolchain output.
    candle = {k: candle[k] for k in ("binary_sha256", "profile", "version", "source_sha256")}
    rust = json.loads((out / "candle.build.json").read_text())["rustc"]
    candle["rustc_version"] = rust.split()[1]

    root = Path(torch.__file__).resolve().parent
    lib = root / "lib"
    abi = int(torch.compiled_with_cxx11_abi())
    subprocess.run(
        [
            "g++", *FLAGS, f"-D_GLIBCXX_USE_CXX11_ABI={abi}", f"-ffile-prefix-map={root}=torch",
            "-isystem", root / "include", "-isystem", root / "include/torch/csrc/api/include",
            "aten.cpp", f"-L{lib}", "-Wl,--no-as-needed", "-ltorch", "-ltorch_cpu", "-lc10",
            "-pthread", "-o", out / "aten",
        ],
        cwd=HERE, check=True,
    )
    libraries = {}
    for name in ("libtorch.so", "libtorch_cpu.so", "libc10.so"):
        with (lib / name).open("rb") as stream:
            libraries[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    aten = {
        "binary_sha256": digest(out / "aten"),
        "g++": subprocess.check_output(["g++", "-dumpfullversion"], text=True).strip(),
        "cxx11_abi": abi,
        "flags": FLAGS,
        "library_sha256": libraries,
        "source_sha256": {
            str(p.relative_to(ROOT)): digest(p)
            for p in (HERE / "aten.cpp", HERE / "run.py", HERE / "run.sh")
        },
    }
    return {"boros": boros, "candle": candle, "aten": aten}, lib


def python_reuse(torch, refs, array):
    # Mirror C++ reuse(), including parameter and scratch creation inside each fit.
    jobs = []
    for shape, (x, y, w, b) in suite.BATCHES.items():
        m, k, n = shape
        jobs.append((shape, (array(x).reshape(m, k), array(y).reshape(m, n), w, b)))

    def train(x, y, w_values, b_values):
        with torch.inference_mode():
            k, n = x.shape[1], y.shape[1]
            if (k, n) == (16, 8):
                w = torch.zeros(k, n, dtype=torch.float64)
                b = torch.zeros(1, n, dtype=torch.float64)
            else:
                w, b = array(w_values).reshape(k, n), array(b_values).reshape(1, n)
            xt = x.T
            residual = torch.empty_like(y)
            db = torch.empty_like(b)
            for _ in range(suite.STEPS):
                torch.addmm(b, x, w, out=residual)
                residual.sub_(y)
                torch.sum(residual, dim=0, keepdim=True, out=db)
                w.addmm_(xt, residual, alpha=-2 * suite.RATE)
                b.add_(db, alpha=-2 * suite.RATE)
            return w, b

    def run(reverse):
        blocks = {}
        for shape, args in reversed(jobs) if reverse else jobs:
            key = suite.train_key("training", shape)
            blocks[key] = suite.measure(
                lambda: train(*args), suite.RUNS, refs[key], f"Python reuse {key}"
            )
        return blocks

    return run


def aten_run(binary, lib, refs, reuse, reverse, parameters):
    schedule = []
    if not reuse:
        for m, k, n, calls in suite.SHAPES:
            schedule.append(("MAT", (m, k, n), calls, suite.key(m, k, n)))
    for shape in suite.BATCHES:
        tag = "REUSE" if reuse else "TRAIN"
        schedule.append((tag, shape, suite.RUNS, suite.train_key("training", shape)))
        if not reuse:
            schedule.append(("AUTO", shape, suite.RUNS, suite.train_key("autodiff", shape)))
    command = [binary]
    if reuse:
        command.append("--reuse")
    if reverse:
        command.append("--reverse")
        schedule.reverse()
    env = dict(os.environ, LD_LIBRARY_PATH=str(lib))
    output = subprocess.check_output(command, env=env, timeout=120, text=True)
    lines = iter(output.splitlines())
    blocks = {}
    for tag, shape, initial, name in schedule:
        header = next(lines).split()
        if header[:-2] != [tag, *map(str, shape)]:
            raise ValueError(f"unexpected ATen output for {name}")
        calls, ns = map(int, header[-2:])
        suite.validate_block(name, ns, calls, initial)
        actual = [float(next(lines)) for _ in refs[name]]
        suite.check("ATen " + name, actual, refs[name], exact=tag == "MAT")
        if tag != "MAT":
            previous = parameters.setdefault(name, actual)
            suite.check("ATen repeated " + name, actual, previous, exact=True)
        blocks[name] = ns, calls
    if next(lines, None) is not None:
        raise ValueError("unexpected extra ATen output")
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory with optimized, candle and both manifests")
    parser.add_argument("--cpu", type=int, help="logical CPU, default is the first available")
    parser.add_argument("--rounds", type=int, default=24, help="positive multiple of 12")
    args = parser.parse_args()
    if args.rounds < 12 or args.rounds % 12:
        parser.error("rounds must be a positive multiple of 12")
    allowed = os.sched_getaffinity(0)
    cpu = min(allowed) if args.cpu is None else args.cpu
    if cpu not in allowed:
        parser.error("CPU outside the affinity mask")
    out = args.output.resolve()
    if (out / "results.json").exists() or (out / "aten").exists():
        parser.error("use a new measurement directory")
    os.sched_setaffinity(0, {cpu})
    os.environ.update(THREADS)
    import torch
    import threadpoolctl

    if torch.version.cuda is not None or torch.version.hip is not None:
        parser.error("use the CPU-only PyTorch wheel")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pools = [
        {"api": p["internal_api"], "threads": p["num_threads"]}
        for p in threadpoolctl.threadpool_info()
    ]
    if not pools or any(p["threads"] != 1 for p in pools):
        raise ValueError("expected one CPU thread per library")

    builds, lib = native_builds(out, torch)
    refs = {
        suite.key(m, k, n): suite.product(m, k, n, *suite.inputs(m, k, n))
        for m, k, n, _ in suite.SHAPES
    }
    for shape, (_, _, w, b) in suite.BATCHES.items():
        final = suite.reference_training(shape)
        if not 0 <= suite.loss(shape, final) < suite.loss(shape, w + b):
            raise ValueError(f"reference loss did not decrease for {shape}")
        for mode in ("training", "autodiff"):
            refs[suite.train_key(mode, shape)] = final

    def array(v):
        return torch.tensor(v, dtype=torch.float64, device="cpu")

    parameters = {"aten": {}, "aten_reuse": {}}
    runners = {
        "boros": lambda rev: suite.native(out / "optimized", "boros_optimized", refs, rev),
        "candle": lambda rev: suite.native(out / "candle", "candle", refs, rev),
        "python": suite.python_workloads("PyTorch", array, refs, torch),
        "python_reuse": python_reuse(torch, refs, array),
        "aten": lambda rev: aten_run(out / "aten", lib, refs, False, rev, parameters["aten"]),
        "aten_reuse": lambda rev: aten_run(out / "aten", lib, refs, True, rev, parameters["aten_reuse"]),
    }
    blocks = {target: {} for target in TARGETS}
    schedule = [plan(i) for i in range(args.rounds)]
    for i, step in enumerate(schedule):
        for target in step["order"]:
            for key, pair in runners[target](step["reverse"]).items():
                blocks[target].setdefault(key, []).append(pair)
        print(f"Checked all six paths for round {i + 1}/{args.rounds}", flush=True)

    model = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    record = {
        "format": 1,
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cpu_model": model,
        "affinity": sorted(os.sched_getaffinity(0)),
        "thread_environment": THREADS,
        "pools": pools,
        "torch_threads": [torch.get_num_threads(), torch.get_num_interop_threads()],
        "torch": str(torch.__version__),
        "threadpoolctl": threadpoolctl.__version__,
        "python": platform.python_version(),
        "linux": platform.release(),
        "machine": platform.machine(),
        "builds": builds,
        "dtype": "binary64",
        "steps": suite.STEPS,
        "rate": suite.RATE,
        "warmups": suite.WARMUPS,
        "minimum_block_ns": suite.MIN_BLOCK_NS,
        "rel_tol": suite.REL_TOL,
        "abs_tol": suite.ABS_TOL,
        "reference_sha256": {
            name: hashlib.sha256(struct.pack(f"<{len(v)}d", *v)).hexdigest()
            for name, v in refs.items()
        },
        "aten_parameters": parameters,
        "schedule": schedule,
        "blocks_ns_calls": blocks,
    }
    with (out / "results.json").open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
