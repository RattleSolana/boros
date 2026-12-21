#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the fixtures and audit a density report with the standard library."""

import argparse
import json
from pathlib import Path
import re

from workload import (
    DENSITIES, ROUNDS, SETUP, THREADS, candle_crates, describe, epoch, fixture, require, sources,
)


def fields(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON field")
    return result


def hashes(mapping, names):
    require(set(mapping) == set(names), "missing or extra digest")
    for value in mapping.values():
        require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) and value != "0"*64,
                "invalid SHA-256")


def check_case(case, percent):
    require(type(case["percent"]) is int and case["percent"] == percent, "wrong density or order")
    require(type(case["nonzero"]) is int, "invalid nonzero count")
    expected = describe(percent, fixture(percent)[2])
    require(all(case[k] == v for k, v in expected.items()), "input bytes or nonzero count changed")
    for key in ("torch_intraop", "torch_interop"):
        require(type(case[key]) is int and case[key] == 1, "wrong PyTorch thread count")
    output = case["output_sha256"]
    hashes(output, epoch.NAMES)
    require(output["boros"] == output["boros_packet"], "Boros outputs differ")
    require(case["files"]["initial.f64"] not in output.values(), "unchanged initial parameters")
    errors = case["max_absolute_error"]
    require(set(errors) == set(epoch.NAMES), "missing parameter comparison")
    for name, value in errors.items():
        require(type(value) in (float, int) and 0 <= value < 1e-10, f"invalid {name} error")
    require(errors["boros"] == errors["boros_packet"] == 0, "wrong reference error")
    rounds = case["rounds"]
    require(len(rounds) == ROUNDS, "incomplete timing block")
    for i, row in enumerate(rounds):
        require(list(row) == epoch.sequence(i), "unbalanced timing order")
        require(all(type(ns) is int and ns > 0 for ns in row.values()), "invalid sample")


def audit(data, expected_sha=None):
    if expected_sha is not None:
        require(epoch.sha(data) == expected_sha, "report digest mismatch")
    record = json.loads(data, object_pairs_hook=fields)
    require(json.dumps(record["setup"], sort_keys=True, allow_nan=False)
            == json.dumps(SETUP, sort_keys=True), "wrong workload or timer scope")
    env = record["environment"]
    require(type(env["logical_cpu"]) is int and env["logical_cpu"] >= 0, "invalid CPU")
    require(env["threads"] == dict.fromkeys(THREADS, "1"), "wrong thread settings")
    for key in ("cpu", "python", "boros", "numpy", "torch"):
        require(isinstance(env[key], str) and env[key].strip(), f"missing {key}")
    require(type(env["torch_mkl"]) is bool, "missing PyTorch backend")
    require(env["candle_crates"] == candle_crates(), "changed Candle crates")
    recorded = env["source_sha256"]
    current = sources()
    hashes(recorded, current)
    for name, digest in current.items():
        # Historical reports carry a trusted digest for the entire archive.
        # Keep auditing the measurement code when the library moves on.
        if expected_sha is None or name.startswith("benchmark/"):
            require(recorded[name] == digest, f"changed measurement source {name}")
    hashes(env["program_sha256"], ("dense_net", "permutation", "candle"))
    cases = record["cases"]
    require(len(cases) == len(DENSITIES), "incomplete density sweep")
    packets = {percent: case["packet_sha256"] for case, percent in zip(cases, DENSITIES, strict=True)}
    hashes(packets, DENSITIES)
    require(len(set(packets.values())) == len(cases), "repeated request")
    for name in epoch.NAMES:
        require(len({c["output_sha256"][name] for c in cases}) == len(cases), "repeated output")
    for case, percent in zip(cases, DENSITIES, strict=True):
        check_case(case, percent)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--sha256", help="trusted digest printed by the original run")
    args = parser.parse_args()
    for case in audit(args.report.read_bytes(), args.sha256):
        print(f"{case['nonzero']:,} nonzero entries ({case['percent']}% nominal)")
        epoch.report(case)


if __name__ == "__main__":
    main()
