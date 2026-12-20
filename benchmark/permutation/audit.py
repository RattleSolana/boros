#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute measured PRM1 comparisons using only the Python 3.11+ standard library."""

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta
from functools import cache
import hashlib
import json
from pathlib import Path
import statistics
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiment as exp
from experiment import FAST, METHODS, baseline, indexed_audit, packet, require, sha

SOURCES = cache(exp.sources)
STAGES = dict(indexed_audit.STAGES)
STAGES.update({name: STAGES[original] | {"permutation"} for name, original in FAST.items()})


@cache
def reference():
    """Build all 458,760 indices from the published recipe without using the SDK."""
    h = hashlib.sha256()
    for epoch in range(120):
        state = 1709 + epoch
        ids = list(range(3823))
        for i in reversed(range(1, len(ids))):
            state = (48271 * state) % 2147483647
            j = state % (i + 1)
            ids[i], ids[j] = ids[j], ids[i]
        h.update(struct.pack("<3823H", *ids))
    return h.hexdigest()


def check_samples(record):
    count = len(record["samples"])
    require(count >= 8 and count % 8 == 0, "incomplete rounds")
    hashes = record["warmup"]["checkpoint_sha256"]
    require(set(hashes) == set(METHODS) and
            all(indexed_audit.previous.valid_digest(digest) for digest in hashes.values()),
            "invalid checkpoint hashes")
    for fast, regular in FAST.items():
        require(hashes[fast] == hashes[regular], "PRM1 changed trained parameters")
    for name in ("fit", "tape", "indexed", "sdk"):
        require(hashes[name] == baseline.FILES["digits.bin"], "changed Boros model")
    positions, adjacent = Counter(), Counter()
    for i, sample in enumerate([record["warmup"], *record["samples"]], -1):
        order = sample["order"]
        require(order == exp.order(i), "wrong order")
        if i >= 0:
            positions.update(enumerate(order))
            adjacent.update(zip(order, order[1:]))
        setup = sample["python_import_and_setup_ns"]
        require(type(setup) is int and setup > 0, "invalid setup time")
        require(sample["checkpoint_sha256"] == hashes, "unstable checkpoint")
        require(sample["request_sha256"] == {"fit": packet.FIT_SHA, "indexed": packet.IDX_SHA,
                "sdk": packet.IDX_SHA}, "different training bytes")
        require(sample["permutation_output_sha256"] == dict.fromkeys(FAST, reference()),
                "different PRM1 order")
        require(set(sample["times_ns"]) == set(METHODS), "missing times")
        for name, keys in STAGES.items():
            times = sample["times_ns"][name]
            require(set(times) == keys | {"total"}
                    and all(type(t) is int and t > 0 for t in times.values()), "invalid duration")
            if keys:
                require(sum(times[k] for k in keys) == times["total"], "invalid total")
    require(len(positions) == 64 and len(adjacent) == 56
            and set(positions.values()) == set(adjacent.values()) == {count // 8},
            "unbalanced scheduling")


def audit(record):
    require(record["format"] == 1 and datetime.fromisoformat(record["utc"]).utcoffset() == timedelta(),
            "wrong format or UTC timestamp")
    indexed_audit.check_inputs(record)
    manifest = record["manifest"]
    require(manifest["additional_sources_sha256"] == SOURCES(), "changed additional sources")
    expected = (exp.PRM / "verdict.sha256").read_text().strip()
    require(indexed_audit.previous.valid_digest(expected) and manifest["permutation_sha256"] == expected,
            "wrong permutation executable")
    require(record["prm_request_hex"] == exp.REQUEST.hex()
            and record["prm_response_bytes"] == 917520 and exp.OUTPUT_SHA == reference(),
            "wrong PRM1 contract")
    require(record["prm_torch_fit1_sha256"] == packet.FIT_SHA, "different PRM1 PyTorch schedule")
    check_samples(record)
    indexed_audit.previous.check_evaluation(record["evaluation"])
    scores = record["native_scores"]
    require(scores["rattle_sha256"] == packet.SCORES_SHA, "wrong Rattle scores")
    for method in ("manual", "autograd"):
        data = scores[method]
        require(data["count"] == 17970 and indexed_audit.previous.valid_digest(data["sha256"])
                and 0 <= data["max_absolute_error"] <= 1e-10, "wrong PyTorch scores")


def controls(record):
    changes = (
        (("prm_request_hex",), "50524d31ef0e7800ad060001", "PRM1 contract"),
        (("prm_response_bytes",), 917518, "PRM1 contract"),
        (("manifest", "permutation_sha256"), "0" * 64, "permutation executable"),
        (("manifest", "runtime", "affinity"), [0, 1], "CPU controls"),
        (("prm_torch_fit1_sha256",), "0" * 64, "PRM1 PyTorch schedule"),
        (("warmup", "checkpoint_sha256", "prm_manual"), "0" * 64, "PRM1 changed"),
        (("samples", 0, "permutation_output_sha256", "sdk"), "0" * 64, "PRM1 order"),
        (("samples", 1, "request_sha256", "sdk"), "0" * 64, "training bytes"),
        (("samples", 2, "times_ns", "prm_autograd", "permutation"), 0, "invalid duration"),
        (("samples", 3, "times_ns", "sdk", "total"), 1, "invalid total"),
        (("samples", 4, "order", 0), "tape", "wrong order"),
        (("samples", 5, "checkpoint_sha256", "sdk"), "0" * 64, "unstable checkpoint"),
        (("evaluation", "absolute_errors", "manual", "parameters"), {}, "numerical comparison"),
        (("native_scores", "manual", "count"), 17969, "PyTorch scores"),
        (("native_scores", "rattle_sha256"), "0" * 64, "Rattle scores"),
    )
    for path, value, reason in changes:
        changed = deepcopy(record)
        group = changed
        for key in path[:-1]:
            group = group[key]
        group[path[-1]] = value
        try:
            audit(changed)
        except ValueError as error:
            require(reason in str(error), f"wrong rejection at {path}")
        else:
            raise ValueError(f"accepted altered record at {path}")
    return len(changes)


def report(record):
    samples = record["samples"]
    print(f"Milliseconds per fit, {len(samples)} rounds, median [inclusive Q1, Q3]")
    totals = {}
    for name in STAGES:
        stages = [s["times_ns"][name] for s in samples]
        totals[name] = [times["total"] / 1e6 for times in stages]
        q1, mid, q3 = statistics.quantiles(totals[name], n=4, method="inclusive")
        parts = [f"{k} {statistics.median(t[k] for t in stages) / 1e6:.3f}"
                 for k in stages[0] if k != "total"]
        print(f"{name:<13} {mid:8.3f} [{q1:.3f}, {q3:.3f}]  {'  '.join(parts)}".rstrip())
    for fast, regular in [*FAST.items(), *(("sdk", name) for name in METHODS
                                         if name not in ("sdk", "indexed"))]:
        ratio = statistics.median(totals[regular]) / statistics.median(totals[fast])
        pairs = [x / y for x, y in zip(totals[regular], totals[fast], strict=True)]
        print(f"{regular} / {fast} medians = {ratio:.4f}x  "
              f"{fast} faster {sum(p > 1 for p in pairs)}/{len(pairs)}, "
              f"at least 1.5x {sum(p >= 1.5 for p in pairs)}/{len(pairs)}")
    print("Every accelerated model matches its original checkpoint. 1,732 / 1,797 correct.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("record", nargs="?", type=Path, default=exp.HERE / "results.json")
    cli.add_argument("--demo", type=Path, help="recheck original CSVs and retained models")
    cli.add_argument("--models", type=Path, help="checkpoint directory, defaults to record parent")
    cli.add_argument("--binaries", type=Path, help="runtime directory with the pinned executables")
    cli.add_argument("--libraries", type=Path, help="torch/lib directory of the installed CPU wheel")
    args = cli.parse_args()
    if args.models and not args.demo:
        cli.error("--models requires --demo")
    try:
        record = json.loads(args.record.read_text())
        audit(record)
        count = controls(record)
        manifest = record["manifest"]
        if args.demo:
            indexed_audit.full_check(record, args.demo, args.models or args.record.parent)
            require(sha(args.demo / "classify") == manifest["files_sha256"]["classify"],
                    "wrong tape binary")
            print("Rechecked every checkpoint, the expanded schedule and all 17,970 scalar scores.")
        if args.binaries:
            for name in packet.pins():
                require(sha(args.binaries / name) == manifest["files_sha256"][name], f"wrong {name}")
            require(sha(args.binaries / "permutation") == manifest["permutation_sha256"],
                    "wrong permutation")
        if args.libraries:
            for name, digest in record["torch_library_sha256"].items():
                require(sha(args.libraries / name) == digest, f"wrong {name}")
        print(f"Audited raw timings and rejected {count} altered records.")
        report(record)
    except (OSError, KeyError, AssertionError, ValueError, TypeError, IndexError, OverflowError,
            struct.error) as error:
        sys.exit(f"Permutation benchmark validation failed: {error}")


if __name__ == "__main__":
    main()
