#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute the published comparison and validate the full warm-up traces."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path

from measure import report, require, sha

# Everything except observations of elapsed time. Covers all 18 packet digests,
# their lengths, the executable pins, host, fixture and source hashes.
MANIFEST = "6492570f88949bcda2c369c061cb3e34040328c4c06930fa004d93c56ad70e10"


def audit(record):
    manifest = {k: v for k, v in record.items() if k != "times_ns"}
    require(sha(json.dumps(manifest, sort_keys=True).encode()) == MANIFEST, "changed manifest")
    require(len(record["times_ns"]) == 24, "expected twelve pairs")
    require(sha(Path(__file__).with_name("measure.py").read_bytes()) ==
            record["sources"]["benchmark/replay/measure.py"], "measurement code changed")
    report(record)


def main():
    record = json.loads(Path(__file__).with_name("results.json").read_bytes())
    audit(record)
    for path, value in (
        (("input_trace", "indexed", 0, 1), 0),
        (("input_trace", "expanded", 16, 2), "0" * 64),
        (("programs", "indexed_verify_net"), "0" * 64),
        (("times_ns", 0, 0), "expanded"),
        (("times_ns", 1, 1), False),
        (("times_ns", 2, 1), -1),
    ):
        altered = deepcopy(record)
        item = altered
        for key in path[:-1]:
            item = item[key]
        item[path[-1]] = value
        try:
            with redirect_stdout(StringIO()):
                audit(altered)
        except ValueError:
            continue
        raise AssertionError(f"accepted altered record at {path}")


if __name__ == "__main__":
    main()
