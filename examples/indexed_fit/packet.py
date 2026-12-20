#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build one IDX1 request, or generate the published Optdigits schedule on stdout."""

import argparse
import hashlib
import operator
import struct
import sys
from pathlib import Path

HEADER = struct.Struct("<4sBBHHBB")
MODEL = struct.Struct("<8sBB")
UPDATE = struct.Struct("<BBd")
LIMIT = 2**500
TRAINING_LIMIT = 2**200
DIGITS_PACKET_SHA256 = "7ffded83b2c590b04e9296259fd7febbf87392845857b847f52b54f661876a66"


def layer_shape(raw):
    if len(raw) < MODEL.size:
        raise ValueError("short layer header")
    magic, k, n = MODEL.unpack_from(raw)
    if magic != b"BOROSLN1" or k > 64 or not 1 <= n <= 64:
        raise ValueError("invalid layer record")
    if len(raw) != MODEL.size + 8 * (k + 1) * n:
        raise ValueError("wrong layer size")
    for (v,) in struct.iter_unpack("<d", raw[MODEL.size:]):
        if not abs(v) <= TRAINING_LIMIT:
            raise ValueError("invalid layer parameter")
    return k, n


def row(values, width):
    if len(values) != width:
        raise ValueError("row width disagrees with network")
    floats = tuple(map(float, values))
    if any(not abs(v) <= LIMIT for v in floats):
        raise ValueError("invalid tensor value")
    return struct.pack(f"<{width}d", *floats)


def encode(layers, inputs, targets, schedule):
    """Encode BOROSLN1 records, matching row iterables and (indices, rate) updates."""
    request = bytearray(HEADER.size)
    depth = 0
    k = n = None
    for layer in layers:
        if depth >= 64:
            raise ValueError("network exceeds 64 layers")
        inputs_here, outputs_here = layer_shape(layer)
        if depth == 0:
            k = inputs_here
        elif n != inputs_here:
            raise ValueError("adjacent layer widths disagree")
        n = outputs_here
        request.extend(layer)
        depth += 1
    if not depth:
        raise ValueError("network is empty")

    rows = 0
    for x, y in zip(inputs, targets, strict=True):
        if rows >= 65535:
            raise ValueError("dataset exceeds 65535 rows")
        request.extend(row(x, k))
        request.extend(row(y, n))
        rows += 1
    if not rows:
        raise ValueError("dataset is empty")

    count = 0
    for indices, rate in schedule:
        if count >= 8192:
            raise ValueError("schedule exceeds 8192 updates")
        m = len(indices)
        if not 1 <= m <= 64:
            raise ValueError("each batch needs 1 to 64 indices")
        rate = float(rate)
        if not 0.0 <= rate <= LIMIT:
            raise ValueError("invalid learning rate")
        checked = []
        for index in indices:
            if isinstance(index, bool):
                raise ValueError("boolean row index")
            j = operator.index(index)
            if not 0 <= j < rows:
                raise ValueError("row index out of bounds")
            checked.append(j)
        request.extend(UPDATE.pack(m, 0, rate))
        request.extend(struct.pack(f"<{m}H", *checked))
        count += 1
    if not count:
        raise ValueError("schedule is empty")
    HEADER.pack_into(request, 0, b"IDX1", depth, 0, count, rows, k, n)
    return bytes(request)


def optdigits(training):
    """Use the same pinned input, initial parameters and shuffles as FIT1."""
    from examples.sequential_fit import digits

    with Path(training).open("rb") as stream:
        data = stream.read(1 << 20)
    if hashlib.sha256(data).hexdigest() != digits.TRAIN_SHA256:
        raise ValueError("expected the official Optdigits training split")
    xs, ys = [], []
    for line in data.splitlines():
        *pixels, label = map(int, line.split(b","))
        xs.append([v / 16 for v in pixels])
        ys.append([float(j == label) for j in range(10)])

    def schedule():
        for epoch in range(digits.EPOCHS):
            order = digits.permutation(epoch)
            for start in range(0, digits.ROWS, digits.BATCH):
                indices = order[start:start + digits.BATCH]
                yield indices, 0.0625 / len(indices)

    initial = b"".join(digits.initial())
    first = MODEL.size + 8 * (64 + 1) * 64
    packet = encode((initial[:first], initial[first:]), xs, ys, schedule())
    if hashlib.sha256(packet).hexdigest() != DIGITS_PACKET_SHA256:
        raise ValueError("unexpected Optdigits packet digest")
    return packet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path, help="official Optdigits train.csv")
    args = parser.parse_args()
    if sys.stdout.isatty():
        parser.error("redirect stdout to an IDX1 file or pipe")
    try:
        sys.stdout.buffer.write(optdigits(args.training))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    main()
