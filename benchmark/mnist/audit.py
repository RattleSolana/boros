#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check immutable MNIST records and recalculate medians without ML dependencies."""

from copy import deepcopy
import json

from measure import HERE, NAMES, ROOT, report, require, sequence, sha

# Manifest covers versions, processor, inputs, programs, sources and outputs.
# Samples also cover the measured order within each balanced round.
RECORDS = {
    "baseline": ("c5d99f762e3b869003ea396b098629431df2d8eb397e976228c647ebd343ce60",
                 "debbd1f4b359448eee70e826b62b6cd712bc3e7cfe2eed2935e2281f58e2bd42"),
}


def audit(name, record):
    meta, samples = RECORDS[name]
    manifest = {k: v for k, v in record.items() if k != "rounds"}
    require(sha(json.dumps(manifest, sort_keys=True).encode()) == meta, "changed manifest")
    for path, digest in record["sources"].items():
        if path.startswith("benchmark/mnist/"):
            require(sha((ROOT/path).read_bytes()) == digest, "measurement code changed")
    rounds = record["rounds"]
    require(len(rounds) == 10, "expected ten balanced rounds")
    for i, row in enumerate(rounds):
        require(list(row) == sequence(i), "method order changed")
        require(all(type(n) is int and n > 0 for n in row.values()), "invalid time")
    require(sha(json.dumps(rounds).encode()) == samples, "changed sample")
    require(set(record["output_sha256"]) == set(NAMES), "missing output")
    require(record["output_sha256"]["boros"] == record["output_sha256"]["boros_packet"],
            "API and packet disagree")
    require(max(record["max_absolute_error"].values()) < 1e-10, "parameter difference too large")


def main():
    for name in RECORDS:
        record = json.loads((HERE / f"{name}.json").read_bytes())
        audit(name, record)
        print(name)
        report(record)
        for path, value in (
            (("programs", "dense_net"), "0"*64),
            (("max_absolute_error", "torch"), 0),
            (("output_sha256", "candle"), "0"*64),
            (("files", "initial.f64"), "0"*64),
            (("rounds", 0, "boros"), 1),
            (("rounds", 1, "torch"), False),
            (("rounds", 2, "candle"), -1),
            (("rounds", 3), dict(reversed(list(record["rounds"][3].items())))),
        ):
            changed = deepcopy(record)
            item = changed
            for key in path[:-1]:
                item = item[key]
            item[path[-1]] = value
            try:
                audit(name, changed)
            except ValueError:
                continue
            raise AssertionError(f"accepted altered record at {path}")


if __name__ == "__main__":
    main()
