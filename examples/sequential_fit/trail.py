#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Record and check every intermediate state of the Boros starter's circle example."""

import argparse
import json
from pathlib import Path
import struct
import sys

if __name__ == "__main__" and not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from boros import Sequential, load, portable, runtime
from boros import _tabular as table
from boros.data import Phase
from boros_run._resources import explain, pack
from boros_run.records import digest, read, require, unique_write

# Both sides agree on the task independently of the file being checked.
WIDTHS = (2, 12, 2)
SCHEDULE = (Phase(epochs=20, lr=.08, batch_size=32, shuffle_seed=1709),)
STEPS = 500
SIZE = 516


def task():
    split = table.prepare(table.demo(), None)
    start = Sequential(*WIDTHS, seed=12345, classifier=True)
    data = start.prepare(split.x, split.y)
    require(len(start.parameters) == SIZE and SCHEDULE[0].updates(data.count) == STEPS,
            "the starter task changed")
    return start, data


def record(checkpoint):
    """Repeat portable training, retaining the full state immediately after each batch."""
    model = load(checkpoint)
    start, data = task()
    require(model.widths == WIDTHS and model.seed == start.seed and model.classifier
            and model.schedule == SCHEDULE and model.scale == 1 and not model._wide, "use the circle demo")
    model._dataset(data, None)
    layers = portable._decode(start)
    x = [struct.unpack("<2d", row) for row in data.x]
    y = [struct.unpack("<2d", row) for row in data.y]
    out = bytearray()
    for ids, rate in data._batches(SCHEDULE, 0):
        portable._step(layers, [x[i] for i in ids], [y[i] for i in ids], rate)
        for k, n, w, b in layers:
            out.extend(b"BOROSLN1" + bytes([k, n]) + pack(w) + pack(b))
    require(len(out) == STEPS*SIZE and out[-SIZE:] == model.parameters,
            "portable training disagrees with the checkpoint")
    return bytes(out)


def first_difference(trail):
    """Only the schedule and the last accepted state enter each reference computation."""
    require(len(trail) == STEPS*SIZE, "expected exactly 500 complete states")
    initial, data = task()
    previous = initial.parameters
    binary = runtime.executable("diff_net")
    header = struct.pack("<4sI", b"DIF1", SIZE)
    one = struct.pack("<4sBBH", b"FIT1", len(WIDTHS)-1, 0, 1)
    for i, (ids, rate) in enumerate(data._batches(SCHEDULE, 0)):
        claim = trail[i*SIZE:(i+1)*SIZE]
        batch = struct.pack("<4Bd", len(ids), data.k, data.n, 0, rate)
        batch += b"".join(data.x[j] for j in ids) + b"".join(data.y[j] for j in ids)
        mask = runtime.invoke(binary, header + claim + one + previous + batch)
        require(len(mask) == SIZE, "unexpected Rattle difference mask")
        if any(mask):
            diff = explain(mask, claim, WIDTHS, limit=1)
            first = diff["changes"][0]
            return {"step": i+1, "file_byte": i*SIZE+first["byte_offset"],
                    "bits_at_step": diff["changed_bits"], "first": first}
        previous = claim
    return None


def challenge(trail):
    """Edit one intermediate record while leaving the final model untouched."""
    changed = bytearray(trail)
    changed[(237-1)*SIZE+10] ^= 1
    require(trail[-SIZE:] == changed[-SIZE:], "final state changed")
    result = first_difference(bytes(changed))
    require(result is not None and result["step"] == 237 and result["bits_at_step"] == 1
            and result["first"]["bits_in_value"] == [0], "unexpected diagnosis")
    return {"changed_trail_sha256": digest(changed), "same_final_state": True, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    writer = commands.add_parser("record", help="record the portable rerun of the starter demo")
    writer.add_argument("checkpoint", type=Path)
    writer.add_argument("output", type=Path)
    audit = commands.add_parser("check", help="replay the provided trail on the pinned Rattle CPU runtime")
    audit.add_argument("trail", type=Path)
    audit.add_argument("--challenge", action="store_true", help="also test an edited copy in memory")
    args = parser.parse_args()
    if args.action == "record":
        data = record(args.checkpoint)
        unique_write(args.output, data)
        print(digest(data))
        return
    data = read(args.trail, STEPS*SIZE)
    error = first_difference(data)
    if error is not None:
        print(json.dumps(error, sort_keys=True))
        sys.exit(1)
    report = {"updates_checked": STEPS, "bytes_per_state": SIZE, "bytes_checked": len(data),
              "trail_sha256": digest(data), "final_state_sha256": digest(data[-SIZE:]),
              "diff_net_sha256": digest(runtime.executable("diff_net").read_bytes())}
    if args.challenge:
        report["challenge"] = challenge(data)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
