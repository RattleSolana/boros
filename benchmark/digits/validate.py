#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit Optdigits timings and numerical agreement without loading PyTorch."""

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta
from functools import cache
import json
import math
from pathlib import Path
import re
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comparison as test
from comparison import METHODS, REQUESTS, TRAINERS, require, sha

STAGES = {
    "fit": {"prepare", "executable", "write"},
    "tape": set(),
    "manual": {"prepare", "updates", "write"},
    "autograd": {"prepare", "updates", "write"},
    "replay": {"prepare", "executable"},
}
SUPPORT = [178, 182, 177, 183, 181, 182, 181, 179, 174, 180]
PREDICTIONS = "4dfb895376376b2fbf39d06d5712bd166c33b1858da0e11949088da77598cd49"
SOURCES = cache(test.sources)


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def check_manifest(manifest):
    runtime = manifest["runtime"]
    require(runtime["machine"] == "x86_64" and len(runtime["affinity"]) == 1
            and type(runtime["affinity"][0]) is int and runtime["affinity"][0] >= 0,
            "invalid CPU affinity")
    require(runtime["torch_threads"] == [1, 1] and runtime["threads"] == test.THREADS
            and runtime["pools"] and all(pool["threads"] == 1 and pool["api"] for pool in runtime["pools"]),
            "invalid thread controls")
    for key in ("cpu", "linux", "python", "numpy", "torch", "threadpoolctl"):
        require(isinstance(runtime[key], str) and runtime[key], f"missing {key}")
    require(manifest["sources_sha256"] == SOURCES(), "changed source files")
    data = manifest["files_sha256"]
    require(set(data) == set(test.FILES) | {"classify", "train_net", "verify_net"}
            and valid_digest(data["classify"]), "bad file list")
    for key, expected in test.FILES.items():
        require(data[key] == expected, f"wrong {key} digest")
    for target in ("train_net", "verify_net"):
        expected = (test.SEQ / target / "verdict.sha256").read_text().strip()
        require(data[target] == expected, f"wrong {target} verdict")


def check_sample(sample, hashes):
    require(sorted(sample["order"]) == sorted(METHODS), "invalid order")
    setup = sample["python_import_and_setup_ns"]
    require(type(setup) is int and setup > 0, "invalid setup time")
    require(sample["request_sha256"] == {k: v for k, (_, v) in REQUESTS.items()},
            "changed request")
    require(sample["checkpoint_sha256"] == hashes, "changed checkpoint")
    require(set(sample["times_ns"]) == set(METHODS), "missing measurement")
    for name, stages in STAGES.items():
        measured = sample["times_ns"][name]
        require(set(measured) == stages | {"total"} and
                all(type(ns) is int and ns > 0 for ns in measured.values()), "invalid duration")
        if stages:
            require(sum(measured[k] for k in stages) == measured["total"], "invalid total")


def check_rounds(record):
    hashes = record["warmup"]["checkpoint_sha256"]
    require(set(hashes) == set(TRAINERS) and all(valid_digest(v) for v in hashes.values()),
            "missing checkpoint digest")
    require(hashes["fit"] == hashes["tape"] == test.FILES["digits.bin"],
            "wrong published checkpoint")
    check_sample(record["warmup"], hashes)
    samples = record["samples"]
    require(len(samples) >= 10 and len(samples) % 10 == 0, "incomplete rounds")
    positions, edges = Counter(), Counter()
    for i, sample in enumerate(samples):
        check_sample(sample, hashes)
        order = sample["order"]
        expected = [METHODS[(i + j) % 5] for j in (0, 1, 4, 2, 3)]
        require(order == (expected[::-1] if i % 2 else expected), "unbalanced schedule")
        positions.update(enumerate(order))
        edges.update(zip(order, order[1:]))
    require(len(positions) == 25 and len(edges) == 20 and
            set(positions.values()) == set(edges.values()) == {len(samples) // 5},
            "unbalanced positions or pairs")


def check_evaluation(data):
    matrix = data["confusion"]
    require(len(matrix) == 10 and all(len(row) == 10 for row in matrix)
            and all(type(n) is int and n >= 0 for row in matrix for n in row)
            and list(map(sum, matrix)) == SUPPORT and sum(matrix[i][i] for i in range(10)) == 1732,
            "wrong confusion matrix")
    require(data["labels_sha256"] == PREDICTIONS, "unexpected predictions")
    errors = data["absolute_errors"]
    require(set(errors) == {"manual", "autograd"}, "missing numerical comparison")
    for result in errors.values():
        for name, count, tol in (("parameters", 4810, 1e-11), ("scores", 17970, 1e-10)):
            bins = result[name]
            require(all(str(float(v)) == v and 0 <= float(v) <= tol and type(n) is int and n > 0
                        for v, n in bins.items()), "invalid numerical error")
            require(sum(bins.values()) == count, "incomplete numerical comparison")


def audit(record):
    require(record["format"] == 1 and record["recipe"] == test.RECIPE, "changed recipe")
    require(datetime.fromisoformat(record["utc"]).utcoffset() == timedelta(), "expected UTC")
    require(record["torch_fit1_sha256"] == REQUESTS["fit"][1], "different PyTorch inputs")
    libraries = record["torch_library_sha256"]
    require(set(libraries) == {"libc10.so", "libtorch.so", "libtorch_cpu.so"} and
            all(valid_digest(v) for v in libraries.values()), "wrong torch library hashes")
    check_manifest(record["manifest"])
    check_rounds(record)
    check_evaluation(record["evaluation"])


def altered_records(record):
    changes = [
        (("recipe", "batch_rows", 59), 64, "changed recipe"),
        (("manifest", "runtime", "affinity"), [0, 1], "CPU affinity"),
        (("manifest", "files_sha256", "train_net"), "0" * 64, "train_net verdict"),
        (("torch_fit1_sha256",), "0" * 64, "PyTorch inputs"),
        (("samples", 0, "order", 1), "fit", "invalid order"),
        (("samples", 1, "times_ns", "fit", "total"), 1, "invalid total"),
        (("samples", 2, "checkpoint_sha256", "manual"), "0" * 64, "changed checkpoint"),
        (("samples", 3, "request_sha256", "replay"), "0" * 64, "changed request"),
        (("evaluation", "confusion", 0, 0), 0, "confusion matrix"),
        (("evaluation", "absolute_errors", "manual", "parameters"), {}, "incomplete numerical"),
        (("evaluation", "absolute_errors", "autograd", "scores"), {"1.0": 17970}, "invalid numerical"),
    ]
    for path, value, expected in changes:
        trial = deepcopy(record)
        parent = trial
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = value
        try:
            audit(trial)
        except ValueError as error:
            require(expected in str(error), f"unexpected rejection at {path}")
        else:
            raise ValueError(f"accepted altered record at {path}")
    return len(changes)


def report(record):
    samples = record["samples"]
    print(f"Milliseconds per full run, {len(samples)} rounds, median [inclusive Q1, Q3]")
    totals = {}
    for name in METHODS:
        stages = [s["times_ns"][name] for s in samples]
        totals[name] = [m["total"] / 1e6 for m in stages]
        q1, mid, q3 = statistics.quantiles(totals[name], n=4, method="inclusive")
        parts = [f"{k} {statistics.median(m[k] for m in stages) / 1e6:.3f}"
                 for k in stages[0] if k != "total"]
        print(f"{name:<9} {mid:8.3f} [{q1:.3f}, {q3:.3f}]  {'  '.join(parts)}")
    setup = statistics.median(s["python_import_and_setup_ns"] for s in samples)
    print(f"Python imports and thread setup outside timed paths {setup / 1e6:.3f} ms")
    for a in ("fit", "tape"):
        for b in ("manual", "autograd"):
            factor = statistics.median(totals[b]) / statistics.median(totals[a])
            pairs = [y / x for x, y in zip(totals[a], totals[b], strict=True)]
            print(f"{b} / {a} = {factor:.4f}x  "
                  f"{a} faster {sum(p > 1 for p in pairs)}/{len(pairs)}, "
                  f"at least 1.5x {sum(p >= 1.5 for p in pairs)}/{len(pairs)}")
    for mode, outputs in record["evaluation"]["absolute_errors"].items():
        for field, bins in outputs.items():
            count = sum(bins.values())
            rms = math.sqrt(math.fsum(n * float(v) ** 2 for v, n in bins.items()) / count)
            print(f"{mode} {field}  n={count}  max={max(map(float, bins)):.5g}  RMS={rms:.5g}")
    print("All paths recorded the same predictions, 1732 / 1797 correct.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, nargs="?", default=test.HERE / "results.json")
    parser.add_argument("--demo", type=Path, help="recompute with original CSVs and digits.bin")
    parser.add_argument("--models", type=Path, help="checkpoint directory, defaults to record parent")
    parser.add_argument("--binaries", nargs=2, type=Path, metavar=("TRAIN_NET", "VERIFY_NET"))
    parser.add_argument("--libraries", type=Path, help="wheel's torch/lib directory")
    args = parser.parse_args()
    if args.models and not args.demo:
        parser.error("--models requires --demo")
    try:
        record = json.loads(args.record.read_text())
        audit(record)
        count = altered_records(record)
        if args.demo:
            models = args.models or args.record.parent
            for name, digest in record["warmup"]["checkpoint_sha256"].items():
                require(sha(models / f"{name}.bin") == digest, "wrong checkpoint file")
            require(test.analyze(args.demo, models) == record["evaluation"], "changed evaluation")
            print("Recomputed all parameter errors, held-out scores and labels.")
        if args.binaries:
            for target, path in zip(("train_net", "verify_net"), args.binaries, strict=True):
                require(sha(path) == record["manifest"]["files_sha256"][target], f"wrong {target}")
            if args.demo:
                require(sha(args.demo / "classify") == record["manifest"]["files_sha256"]["classify"],
                        "wrong classify binary")
        if args.libraries:
            for name, digest in record["torch_library_sha256"].items():
                require(sha(args.libraries / name) == digest, f"wrong {name}")
        print(f"Checked raw measurements and rejected {count} altered records.")
        report(record)
    except (OSError, ValueError, KeyError, IndexError, TypeError, AssertionError, OverflowError) as error:
        sys.exit(f"Optdigits audit failed: {error}")


if __name__ == "__main__":
    main()
