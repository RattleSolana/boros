#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare two encodings of the same Optdigits replay on one logical CPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import struct
import sys
from time import perf_counter_ns
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from boros import Sequential, runtime
from boros.data import csv_training
from boros_run.records import require

TRAIN = "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd"
MODEL = "106a4b1d3334ce559b1f8cb2345d3bcae81428569ce0af3e7f8bac6222c690d5"
PATHS = ("indexed", "expanded")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def measure(training, cpu, count):
    require(count >= 4 and count % 2 == 0, "choose an even number of pairs >= 4")
    os.sched_setaffinity(0, {cpu})
    require(os.sched_getaffinity(0) == {cpu}, "CPU affinity changed")
    require(sha(training.read_bytes()) == TRAIN, "expected original training CSV")
    x, y = csv_training(training, 10, True)
    model = Sequential(64, 64, 10, scale=16, classifier=True).fit(x, y, epochs=120, lr=.0625)
    require(model.updates == 7200 and sha(struct.pack("<8sI", b"BOROSDG1", 120)
                                        + model.parameters) == MODEL, "wrong checkpoint")
    calls = []
    invoke = runtime.invoke

    def collect(program, data):
        calls.append([program.name, len(data), sha(data)])
        return invoke(program, data)

    # Instrument the warm-ups alone. Each timed verify rebuilds and reruns the whole schedule.
    traces = {}
    for name in PATHS:
        calls.clear()
        with patch.object(runtime, "invoke", collect):
            require(model.verify(x, y, expanded=name == "expanded"), "warm-up failed")
        traces[name] = calls.copy()
    rounds = []
    for i in range(count):
        for name in (PATHS if i % 2 == 0 else PATHS[::-1]):
            begin = perf_counter_ns()
            ok = model.verify(x, y, expanded=name == "expanded")
            elapsed = perf_counter_ns() - begin
            require(ok, "replay rejected")
            rounds.append([name, elapsed])
    binaries = {entry[0] for trace in traces.values() for entry in trace}
    return {
        "train_sha256": TRAIN, "model_sha256": MODEL, "updates": model.updates,
        "cpu": next(s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")),
        "logical_cpu": cpu, "python": platform.python_version(), "kernel": platform.release(),
        "input_trace": traces, "times_ns": rounds,
        "programs": {name: sha(runtime.executable(name).read_bytes()) for name in sorted(binaries)},
        "sources": {str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in (
            Path(__file__).resolve(), ROOT / "boros/network.py", ROOT / "boros/data.py",
            ROOT / "boros/runtime.py")},
    }


def report(record):
    require(record["train_sha256"] == TRAIN and record["model_sha256"] == MODEL
            and record["updates"] == 7200, "wrong fixture")
    require(len(record["times_ns"]) >= 8 and len(record["times_ns"]) % 4 == 0, "unbalanced")
    samples = {name: [] for name in PATHS}
    for i, (name, ns) in enumerate(record["times_ns"]):
        require(name == (PATHS + PATHS[::-1])[i % 4] and type(ns) is int and ns > 0, "bad timing")
        samples[name].append(ns)
    for name in PATHS:
        trace = record["input_trace"][name]
        programs = (["indexed_verify_net"] if name == "indexed"
                    else ["train_net"] * 16 + ["verify_net"])
        require([entry[0] for entry in trace] == programs, "wrong replay calls")
        size = sum(entry[1] for entry in trace)
        require(size == (3329756 if name == "indexed" else 272365456), "wrong replay bytes")
        print(f"{name}: {size:,} input bytes, {len(trace)} calls, "
              f"{statistics.median(samples[name]) / 1e6:.3f} ms median")
    a, b = (samples[n] for n in PATHS)
    print(f"Speedup {statistics.median(b)/statistics.median(a):.3f}x, "
          f"indexed ahead in {sum(i < j for i, j in zip(a, b, strict=True))}/{len(a)} pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path, help="train.csv from boros digits")
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=12)
    args = parser.parse_args()
    record = measure(args.training, args.cpu, args.pairs)
    report(record)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
