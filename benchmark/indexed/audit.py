#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit indexed training measurements with Python 3.11+ and the standard library."""

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta
from functools import cache
import hashlib
import io
import json
from pathlib import Path
import statistics
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import packet
from packet import METHODS, baseline, require, sha
import validate as previous  # Reuse the numerical audit in benchmark/digits/validate.py

SOURCES = cache(packet.sources)
TABLE_SHA = "66426e0017838c68e1246144e172dbe858d315a5a9c43d3ff1b872627e736fa3"
STAGES = {
    "indexed": {"prepare", "executable", "write"},
    "fit": {"prepare", "executable", "write"},
    "tape": set(),
    "manual": {"prepare", "updates", "write"},
    "autograd": {"prepare", "updates", "write"},
}


@cache
def schedule():
    """Reconstruct the 7,200 index lists independently, even without the CSV."""
    h = hashlib.sha256()
    for epoch in range(120):
        rows = list(range(3823))
        state = 1709 + epoch
        for i in range(3822, 0, -1):
            state = state * 48271 % 2147483647
            j = state % (i + 1)
            rows[i], rows[j] = rows[j], rows[i]
        for start in range(0, 3823, 64):
            group = rows[start:start + 64]
            h.update(struct.pack("<BBd", len(group), 0, 0.0625 / len(group)))
            h.update(struct.pack(f"<{len(group)}H", *group))
    return h.hexdigest()


def check_inputs(record):
    require(record["recipe"] == baseline.RECIPE, "wrong training recipe")
    sizes = record["request_bytes"]
    require(sizes == packet.sizes() and sum(sizes["fit"].values()) == packet.FIT_BYTES
            and sum(sizes["indexed"].values()) == packet.IDX_BYTES, "incorrect packet sizes")
    require(record["expansion"] == {
        "expanded_fit_sha256": packet.FIT_SHA, "table_sha256": TABLE_SHA,
        "updates_sha256": schedule(),
    }, "wrong packet expansion")
    require(record["torch_fit1_sha256"] == packet.FIT_SHA, "different PyTorch schedule")
    manifest = record["manifest"]
    require(manifest["sources_sha256"] == SOURCES(), "changed source files")
    files = manifest["files_sha256"]
    require(files == {**baseline.FILES, **packet.pins(), "classify": files["classify"]}
            and previous.valid_digest(files["classify"]), "unexpected files or verdicts")
    libraries = record["torch_library_sha256"]
    require(set(libraries) == {"libc10.so", "libtorch.so", "libtorch_cpu.so"}
            and all(previous.valid_digest(d) for d in libraries.values()), "wrong torch libraries")
    host = manifest["runtime"]
    require(host["machine"] == "x86_64" and len(host["affinity"]) == 1
            and type(host["affinity"][0]) is int and host["affinity"][0] >= 0
            and host["threads"] == baseline.THREADS and host["torch_threads"] == [1, 1]
            and host["pools"] and all(p["api"] and p["threads"] == 1 for p in host["pools"]),
            "invalid CPU controls")
    for key in ("cpu", "linux", "torch", "numpy", "python", "threadpoolctl"):
        require(isinstance(host[key], str) and host[key], f"missing {key}")


def check_samples(record):
    hashes = record["warmup"]["checkpoint_sha256"]
    require(set(hashes) == set(METHODS) and all(previous.valid_digest(v) for v in hashes.values()),
            "bad model hashes")
    for name in ("indexed", "fit", "tape"):
        require(hashes[name] == baseline.FILES["digits.bin"], "different Boros model")
    count = len(record["samples"])
    require(count >= 10 and count % 10 == 0, "incomplete rounds")
    positions, adjacent = Counter(), Counter()
    for i, sample in enumerate([record["warmup"], *record["samples"]], -1):
        order = sample["order"]
        expected = list(METHODS)
        if i >= 0:
            expected = [METHODS[(i + j) % 5] for j in (0, 1, 4, 2, 3)]
            if i % 2:
                expected.reverse()
            positions.update(enumerate(order))
            adjacent.update(zip(order, order[1:]))
        require(order == expected, "wrong trial order")
        setup = sample["python_import_and_setup_ns"]
        require(type(setup) is int and setup > 0, "wrong setup time")
        require(sample["checkpoint_sha256"] == hashes, "changed checkpoint")
        require(sample["request_sha256"] == {"fit": packet.FIT_SHA, "indexed": packet.IDX_SHA},
                "changed request bytes")
        measurements = sample["times_ns"]
        require(set(measurements) == set(METHODS), "missing times")
        for name, stages in STAGES.items():
            times = measurements[name]
            require(set(times) == stages | {"total"}
                    and all(type(t) is int and t > 0 for t in times.values()), "invalid durations")
            if stages:
                require(sum(times[k] for k in stages) == times["total"], "invalid total time")
    require(len(positions) == 25 and len(adjacent) == 20
            and set(positions.values()) == set(adjacent.values()) == {count // 5},
            "unbalanced trial schedule")


def audit(record):
    require(record["format"] == 1 and datetime.fromisoformat(record["utc"]).utcoffset() == timedelta(),
            "wrong format or timestamp")
    check_inputs(record)
    check_samples(record)
    previous.check_evaluation(record["evaluation"])
    scores = record["native_scores"]
    require(scores["rattle_sha256"] == packet.SCORES_SHA, "different Rattle scores")
    for name in ("manual", "autograd"):
        values = scores[name]
        require(values["count"] == 17970 and previous.valid_digest(values["sha256"])
                and 0 <= values["max_absolute_error"] <= 1e-10, "wrong native score check")


def negative_controls(record):
    changes = (
        (("request_bytes", "indexed", "indices"), 1, "packet sizes"),
        (("expansion", "updates_sha256"), "0" * 64, "packet expansion"),
        (("manifest", "runtime", "affinity"), [0, 1], "CPU controls"),
        (("manifest", "files_sha256", "indexed_fit"), "0" * 64, "files or verdicts"),
        (("samples", 0, "order", 0), "tape", "trial order"),
        (("samples", 1, "times_ns", "indexed", "total"), 1, "total time"),
        (("samples", 2, "checkpoint_sha256", "indexed"), "0" * 64, "changed checkpoint"),
        (("samples", 3, "request_sha256", "indexed"), "0" * 64, "request bytes"),
        (("native_scores", "rattle_sha256"), "0" * 64, "Rattle scores"),
        (("native_scores", "manual", "count"), 17969, "native score"),
        (("evaluation", "absolute_errors", "autograd", "parameters"), {}, "numerical comparison"),
    )
    for path, value, expected in changes:
        trial = deepcopy(record)
        parent = trial
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = value
        try:
            audit(trial)
        except ValueError as error:
            require(expected in str(error), f"unexpected rejection for {path}")
        else:
            raise ValueError(f"accepted changed record at {path}")
    return len(changes)


def full_check(record, demo, models):
    for name, digest in record["warmup"]["checkpoint_sha256"].items():
        require(sha(models / f"{name}.bin") == digest, f"wrong {name} file")
    require((models / "indexed.bin").read_bytes() == (demo / "digits.bin").read_bytes(),
            "indexed checkpoint differs")
    require(baseline.analyze(demo, models) == record["evaluation"], "changed scalar evaluation")
    indexed = baseline.classify.read_model(models / "indexed.bin", 120)
    scores = hashlib.sha256()
    for line in (demo / "test.csv").read_bytes().splitlines():
        pixels = list(map(int, line.split(b",")[:-1]))
        _, values = baseline.classify.infer(pixels, indexed)
        scores.update(struct.pack("<10d", *values))
    require(scores.hexdigest() == record["native_scores"]["rattle_sha256"],
            "scalar scores differ from PRD1")
    buffer = io.BytesIO()
    packet.request(demo / "train.csv", buffer)
    raw = buffer.getvalue()
    require(packet.inspect(raw) == record["expansion"], "wrong regenerated request")
    # Keep the permutation and every batch shape intact, but swap two examples.
    first = 12 + 38500 + 3823 * 592 + 10
    changed = bytearray(raw)
    changed[first:first + 4] = raw[first + 2:first + 4] + raw[first:first + 2]
    try:
        packet.inspect(changed)
    except ValueError as error:
        require("expansion differs" in str(error), "unexpected order rejection")
    else:
        raise ValueError("accepted a different row order")


def report(record):
    samples = record["samples"]
    ratio = packet.FIT_BYTES / packet.IDX_BYTES
    print(f"Training request bytes  FIT1 {packet.FIT_BYTES:,}  IDX1 {packet.IDX_BYTES:,}")
    print(f"FIT1 / IDX1 = {ratio:.4f}x  reduction {100 * (1 - 1 / ratio):.4f}%")
    print(f"Milliseconds per fit, {len(samples)} rounds, median [inclusive Q1, Q3]")
    totals = {}
    for name in STAGES:
        times = [s["times_ns"][name] for s in samples]
        totals[name] = [m["total"] / 1e6 for m in times]
        q1, mid, q3 = statistics.quantiles(totals[name], n=4, method="inclusive")
        stages = [f"{k} {statistics.median(m[k] for m in times) / 1e6:.3f}"
                  for k in times[0] if k != "total"]
        print(f"{name:<9} {mid:8.3f} [{q1:.3f}, {q3:.3f}]  {'  '.join(stages)}".rstrip())
    for name in METHODS[:-1]:
        speed = statistics.median(totals[name]) / statistics.median(totals["indexed"])
        pairs = [a / b for a, b in zip(totals[name], totals["indexed"], strict=True)]
        print(f"{name} / indexed medians = {speed:.4f}x  "
              f"indexed faster {sum(x > 1 for x in pairs)}/{len(pairs)}, "
              f"at least 1.5x {sum(x >= 1.5 for x in pairs)}/{len(pairs)}")
    for mode in ("manual", "autograd"):
        params = record["evaluation"]["absolute_errors"][mode]["parameters"]
        scores = record["native_scores"][mode]
        print(f"{mode} maximum absolute error  parameters {max(map(float, params)):.5g}, "
              f"native scores {scores['max_absolute_error']:.5g}")
    print("All 1,797 recorded predictions agree. 1,732 correct.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("record", type=Path, nargs="?", default=packet.HERE / "results.json")
    cli.add_argument("--demo", type=Path, help="recheck original CSVs and retained models")
    cli.add_argument("--models", type=Path, help="checkpoint directory, defaults to record parent")
    cli.add_argument("--binaries", nargs=3, type=Path, metavar=("INDEXED", "TRAIN", "PREDICT"))
    cli.add_argument("--libraries", type=Path, help="PyTorch wheel's torch/lib directory")
    args = cli.parse_args()
    if args.models and not args.demo:
        cli.error("--models requires --demo")
    try:
        record = json.loads(args.record.read_text())
        audit(record)
        count = negative_controls(record)
        if args.demo:
            full_check(record, args.demo, args.models or args.record.parent)
            print("Recreated the FIT1 digest from IDX1, rejected swapped rows and rechecked all models.")
        if args.binaries:
            files = record["manifest"]["files_sha256"]
            labels = ("indexed_fit", "train_net", "predict_net")
            for key, path in zip(labels, args.binaries, strict=True):
                require(sha(path) == files[key], f"changed {key}")
            if args.demo:
                require(sha(args.demo / "classify") == files["classify"], "changed classifier")
        if args.libraries:
            for name, digest in record["torch_library_sha256"].items():
                require(sha(args.libraries / name) == digest, f"changed {name}")
        print(f"Audited raw timings and rejected {count} altered records.")
        report(record)
    except (OSError, KeyError, ValueError, TypeError, IndexError, OverflowError, AssertionError,
            struct.error) as error:
        sys.exit(f"Indexed benchmark validation failed: {error}")


if __name__ == "__main__":
    main()
