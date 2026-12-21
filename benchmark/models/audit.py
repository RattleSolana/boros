#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rebuild the example fixtures and check model benchmark records with the standard library."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import struct

from workload import (
    ATOL, CASES, METHODS, ROOT, SETUP, THREADS, UPDATES, cnn, digest, orders, report, seq, sources,
)

import boros as b
from boros_run.records import require


def pack(values):
    def flatten(items):
        for v in items:
            if isinstance(v, (tuple, list)):
                yield from flatten(v)
            else:
                yield v

    data = list(flatten(values))
    return struct.pack(f"<{len(data)}d", *data)


def expected(name, archive):
    spec = CASES[name]
    b.manual_seed(spec["seed"])
    if name == "cnn":
        model, _ = cnn.make_model()
        if archive is None:
            initial = pack(p.tolist() for p in model.parameters())
            require(len(initial) == 8 * spec["parameters"], "wrong model size")
            return None, digest(initial), len(model.state_dict())
        rows = cnn.dataset(archive)["train.csv"].splitlines()

        def pair(row):
            *pixels, y = map(int, row.split(b","))
            return [v/16 for v in pixels], y
    else:
        model = seq.Reverse()
        rows = seq.sequences()[:seq.TRAIN]

        def pair(row):
            return row + [seq.SEP] + row[::-1][:-1], [-100]*seq.LENGTH + row[::-1]

    # Reconstruct the loader's first epoch independently of its batching code.
    require(len(rows) == spec["train_rows"], "wrong training split")
    order = list(range(len(rows)))
    random.Random(f"{spec['shuffle_seed']}:0").shuffle(order)
    size = spec["batch_size"]
    batches = sha256()
    for start in range(0, (UPDATES + 1)*size, size):
        x, y = zip(*(pair(rows[i]) for i in order[start:start+size]), strict=True)
        batches.update(pack(x))
        batches.update(pack(y))
    initial = pack(p.tolist() for p in model.parameters())
    require(len(initial) == 8 * spec["parameters"], "wrong model size")
    return batches.hexdigest(), digest(initial), len(model.state_dict())


def hashes(values):
    for value in values:
        require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) and value != "0"*64,
                "invalid SHA-256")


def number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def check_case(name, case, archive, blocks):
    inputs, initial, leaves = expected(name, archive)
    hashes([case["batches_sha256"]])
    require((inputs is None or case["batches_sha256"] == inputs) and case["initial_sha256"] == initial,
            "changed data order or initialization")
    params = CASES[name]["parameters"]
    trace = case["replay"]
    hashes([trace["request_sha256"], trace["result_sha256"]])
    length = 8*(UPDATES + 3*params)
    minimum = 18 + 4*leaves + 24*params + UPDATES*(2 + 68*leaves)
    require(type(trace["request_bytes"]) is int and minimum < trace["request_bytes"] <= (512 << 20)
            and trace["result_bytes"] == length and trace["changed_byte"] == length - 1
            and trace["verified"] is True, "invalid replay summary")

    outputs, losses = case["output_sha256"], case["losses"]
    errors, steps = case["max_absolute_error"], case["step_max_absolute_error"]
    require(outputs.keys() == losses.keys() == errors.keys() == set(METHODS), "missing method")
    require(steps.keys() == set(METHODS) - {"boros_run"}, "missing intermediate checks")
    require(outputs["boros_step"] == outputs["boros_run"], "Boros training paths differ")
    for method in METHODS:
        stored, history, err = outputs[method], losses[method], errors[method]
        require(stored.keys() == err.keys() == {"parameters", "exp_avg", "exp_avg_sq", "losses", "logits"},
                "missing numerical output")
        hashes(stored.values())
        require(stored["parameters"] != initial, "unchanged model")
        require(len(history) == UPDATES and all(number(x) for x in history)
                and digest(pack(history)) == stored["losses"], "invalid loss history")
        require(all(number(v) and v < ATOL for v in err.values()), "excessive numerical error")
        require(err["losses"] == max(abs(x-y) for x, y in zip(history, losses["boros_step"], strict=True)),
                "wrong loss difference")
        if method.startswith("boros"):
            require(max(err.values()) == 0, "Boros results differ")
        if method in steps:
            updates = steps[method]
            require(len(updates) == UPDATES and all(number(v) and v < ATOL for v in updates),
                    "excessive intermediate error")
            require(max(err[k] for k in ("parameters", "exp_avg", "exp_avg_sq")) <= updates[-1],
                    "final state disagrees with last step")
            if method == "boros_step":
                require(max(updates) == 0, "wrong intermediate reference")

    for row, order in zip(case["rounds_ns"], orders(blocks), strict=True):
        require(list(row) == order, "timing order changed")
        require(all(type(v) is int and v > 0 for v in row.values()), "invalid timing sample")


def fields(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def audit(data, archive, expected_sha=None):
    if expected_sha is not None:
        require(digest(data) == expected_sha, "report digest changed")
    record = json.loads(data, object_pairs_hook=fields)
    require(json.dumps(record["setup"], sort_keys=True, allow_nan=False) == json.dumps(SETUP, sort_keys=True),
            "wrong training setup")
    meta, blocks = record["environment"], record["blocks"]
    require(type(blocks) is int and 0 <= blocks <= 10, "invalid block count")
    require(type(meta["logical_cpu"]) is int and meta["logical_cpu"] >= 0, "invalid CPU")
    require(meta["threads"] == dict.fromkeys(THREADS, "1"), "wrong thread setup")
    for key in ("torch_intraop", "torch_interop"):
        require(type(meta[key]) is int and meta[key] == 1, "wrong PyTorch thread count")
    for key in ("cpu", "boros", "python", "numpy", "torch"):
        require(isinstance(meta[key], str) and meta[key].strip(), f"missing {key}")
    require(type(meta["torch_mkl"]) is bool, "invalid backend")
    require(expected_sha is not None or archive is not None, "supply the Optdigits archive or a trusted report digest")
    current, recorded = sources(), meta["source_sha256"]
    require(current.keys() == recorded.keys(), "missing measurement source")
    hashes(recorded.values())
    for name, value in current.items():
        if expected_sha is None or name.startswith("benchmark/"):
            require(recorded[name] == value, f"changed source {name}")
    pins = {k: (ROOT/"examples"/k/"verdict.sha256").read_text().strip()
            for k in ("graph_session", "graph_train")}
    programs = meta["program_sha256"]
    hashes(programs.values())
    require(programs.keys() == pins.keys(), "missing program")
    if expected_sha is None:
        require(programs == pins, "runtime differs from checked-in pins")
    if archive is None:
        print("Using the pinned CNN batch digest. Supply --archive to rebuild it from Optdigits.")
    require(set(record["cases"]) == set(CASES), "missing model")
    for name, case in record["cases"].items():
        check_case(name, case, archive, blocks)
    return record["cases"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--sha256", help="digest printed by the original measurement")
    args = parser.parse_args()
    cases = audit(args.report.read_bytes(), args.archive, args.sha256)
    for name, case in cases.items():
        report(name, case)


if __name__ == "__main__":
    main()
