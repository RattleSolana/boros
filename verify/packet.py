#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prepare one Linear training claim for the proof-enabled Boros verifier."""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import struct
import sys

MAX_LAYER = 33290
MAX_PACKET = 132132
BOUND = 2.0**200
HEADER = struct.Struct("<4sBBBBd")


def read(path, limit):
    with Path(path).open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{path} exceeds {limit} bytes")
    return data


def pack(values):
    return struct.pack(f"<{len(values)}d", *values)


def finite(data):
    return all(abs(x) <= BOUND for (x,) in struct.iter_unpack("<d", data))


def size(inputs, outputs):
    if not (0 <= inputs <= 64 and 1 <= outputs <= 64):
        raise ValueError("expected 0–64 inputs and 1–64 outputs")
    return 10 + 8 * (inputs + 1) * outputs


def zeros(inputs, outputs):
    return b"BOROSLN1" + bytes([inputs, outputs]) + bytes(size(inputs, outputs) - 10)


def layer(data, inputs, outputs):
    if len(data) != size(inputs, outputs) or data[:10] != b"BOROSLN1" + bytes([inputs, outputs]):
        raise ValueError("expected a complete BOROSLN1 layer with the requested dimensions")
    if not finite(data[10:]):
        raise ValueError("layer outside the training domain")
    return data


@dataclass(frozen=True)
class Batch:
    rows: int
    inputs: int
    outputs: int
    features: bytes
    targets: bytes

    def __post_init__(self):
        size(self.inputs, self.outputs)
        if not 0 <= self.rows <= 64:
            raise ValueError("expected 0–64 rows")
        for data, width in ((self.features, self.inputs), (self.targets, self.outputs)):
            if len(data) != self.rows * width * 8 or not finite(data):
                raise ValueError("invalid shape or out-of-domain batch")

    @classmethod
    def from_csv(cls, path, outputs):
        """Parse a headerless CSV, with the last outputs columns as targets."""
        if not 1 <= outputs <= 64:
            raise ValueError("expected 1–64 outputs")
        lines = read(path, 1 << 20).decode("ascii").splitlines()
        if not 1 <= len(lines) <= 64:
            raise ValueError("expected 1–64 CSV rows")
        inputs = len(lines[0].split(",", 128)) - outputs
        if not 1 <= inputs <= 64:
            raise ValueError("expected 1–64 features per row")
        xs, ys = [], []
        for i, line in enumerate(lines, 1):
            fields = line.split(",", 128)
            if len(fields) != inputs + outputs:
                raise ValueError(f"inconsistent CSV width at row {i}")
            values = [float(v) for v in fields]
            xs.extend(values[:inputs])
            ys.extend(values[inputs:])
        return cls(len(lines), inputs, outputs, pack(xs), pack(ys))

    def packet(self, initial, claimed, steps, rate):
        if not (0 <= steps <= 255 and 0 <= rate <= BOUND and math.isfinite(rate)):
            raise ValueError("use 0–255 steps and a nonnegative finite rate at most 2^200")
        header = HEADER.pack(b"SGD1", self.rows, self.inputs, self.outputs, steps, rate)
        return b"".join((
            header,
            layer(initial, self.inputs, self.outputs),
            self.features,
            self.targets,
            layer(claimed, self.inputs, self.outputs),
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path, help="ordered headerless numeric CSV")
    parser.add_argument("claimed", type=Path, help="worker's BOROSLN1 result")
    parser.add_argument("--initial", type=Path, help="trusted starting layer (default zero)")
    parser.add_argument("--outputs", type=int, required=True, help="number of target columns")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--rate", type=float, required=True)
    args = parser.parse_args()
    try:
        data = Batch.from_csv(args.training, args.outputs)
        initial = read(args.initial, MAX_LAYER) if args.initial else zeros(data.inputs, data.outputs)
        claim = data.packet(initial, read(args.claimed, MAX_LAYER), args.steps, args.rate)
        if sys.stdout.isatty():
            parser.error("redirect the binary packet to a file or pipe it to the verifier")
        sys.stdout.buffer.write(claim)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
