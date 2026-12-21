#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One-thread synthetic SGD sweep using the existing dense MNIST training paths."""

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

from workload import (
    DENSITIES, ROUNDS, SETUP, THREADS, candle_crates, describe, epoch, fixture, require, sources,
)


def check_affinity(cpu):
    require(os.sched_getaffinity(0) == {cpu}, "wrong host affinity")
    # The sole persistent child at this point is the Candle epoch worker.
    children = Path("/proc/thread-self/children").read_text().split()
    require(len(children) == 1, "expected one Candle process")
    worker = int(children[0])
    for thread in Path(f"/proc/{worker}/task").iterdir():
        require(os.sched_getaffinity(int(thread.name)) == {cpu}, "wrong Candle affinity")


def measure(percent, binary, cpu, folder, *, rounds=ROUNDS):
    import numpy as np
    import torch

    initial, ids, files = fixture(percent)
    result = describe(percent, files)
    require(epoch.runtime.permutation(epoch.N, 1, epoch.SEED) == files["order.u16"],
            "independent permutation differs")
    for name, raw in files.items():
        (folder/name).write_bytes(raw)
    x = memoryview(files["images.u8"]).cast("B", (epoch.N, epoch.K))
    y = memoryview(files["labels.u8"])
    train, packet, digest = epoch.boros_runs(initial, x, y, reuse=True)
    autograd, explicit = epoch.torch_runs(x, y, ids, initial.state_bytes)
    result.update(packet_sha256=digest, torch_intraop=torch.get_num_threads(),
                  torch_interop=torch.get_num_interop_threads())
    hashes, errors, samples = {}, {}, []
    with epoch.candle_run(binary, folder) as candle:
        methods = {"boros": train, "torch": autograd, "candle": candle,
                   "boros_packet": packet, "torch_explicit": explicit}
        for name in epoch.NAMES:
            _, state = methods[name]()
            require(len(state) == 8 * epoch.SIZE, "wrong parameter count")
            values = np.frombuffer(state, dtype="<f8")
            require(np.isfinite(values).all(), f"nonfinite {name} state")
            if name == "boros":
                reference = values
            hashes[name] = epoch.sha(state)
            errors[name] = float(np.max(np.abs(values - reference)))
            require(errors[name] < 1e-10, f"{name} parameters disagree")
        require(hashes["boros"] == hashes["boros_packet"], "Boros API and packet differ")
        check_affinity(cpu)
        for i in range(rounds):
            row = {}
            for name in epoch.sequence(i):
                ns, state = methods[name]()
                require(type(ns) is int and ns > 0, "invalid sample")
                require(epoch.sha(state) == hashes[name], f"{name} parameters changed")
                row[name] = ns
            samples.append(row)
        check_affinity(cpu)
    result.update(output_sha256=hashes, max_absolute_error=errors, rounds=samples)
    return result


def worker(args):
    # torch_runs sets PyTorch's interop count, which can only be done once per process.
    for key in THREADS:
        require(os.environ.get(key) == "1", f"set {key}=1")
    require(os.environ.get("CANDLE_CPU_AFFINITY", "0") == "0", "disable Candle repinning")
    os.sched_setaffinity(0, {args.cpu})
    import numpy as np
    import torch

    programs = {name: epoch.runtime.executable(name) for name in ("dense_net", "permutation")}
    programs["candle"] = args.candle
    cpuinfo = Path("/proc/cpuinfo").read_text().splitlines()
    metadata = {
        "cpu": next(line.split(":", 1)[1].strip() for line in cpuinfo if line.startswith("model name")),
        "logical_cpu": args.cpu, "threads": {k: os.environ[k] for k in THREADS},
        "python": platform.python_version(), "boros": epoch.__version__, "numpy": np.__version__,
        "torch": torch.__version__, "torch_mkl": torch.backends.mkl.is_available(),
        "candle_crates": candle_crates(), "source_sha256": sources(),
        "program_sha256": {name: epoch.sha(path.read_bytes()) for name, path in programs.items()},
    }
    with TemporaryDirectory(prefix="boros-density-") as temp:
        case = measure(args.worker, args.candle, args.cpu, Path(temp))
    return metadata, case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", required=True, type=int, help="one available logical CPU")
    parser.add_argument("--candle", required=True, type=Path, help="release boros-mnist-candle binary")
    parser.add_argument("--out", required=True, type=Path, help="new report file")
    parser.add_argument("--worker", type=int, choices=DENSITIES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    require(not args.out.exists(), "choose a new report path")
    if args.worker:
        print(json.dumps(worker(args), allow_nan=False))
        return
    record = {"setup": SETUP, "cases": []}
    for percent in DENSITIES:
        print(f"Synthetic data, nominally {percent}% nonzero", flush=True)
        command = [sys.executable, "-B", __file__, *sys.argv[1:], "--worker", str(percent)]
        metadata, case = json.loads(subprocess.check_output(command))
        require(record.setdefault("environment", metadata) == metadata, "environment changed")
        require(case["percent"] == percent, "wrong density case")
        record["cases"].append(case)
        epoch.report(case)
    data = (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()
    epoch.unique_write(args.out, data)
    print("Report SHA-256", epoch.sha(data))


if __name__ == "__main__":
    main()
