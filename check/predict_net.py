#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare a proof-enabled PRD1 executable with scalar Python predictions."""

import argparse
import hashlib
import os
from pathlib import Path
import random
import struct
import subprocess

from classify import infer, read_model
from sequential import pack, payload, predict


def request(depth, rows, width, features, layers):
    return struct.pack("<4s4B", b"PRD1", depth, rows, width, 0) + pack(features) + layers


def run(binary, packet, expected):
    call = subprocess.run([binary], input=packet, capture_output=True, timeout=30)
    status = 1 if expected is None else 0
    if call.returncode != status or call.stdout != (expected or b""):
        raise AssertionError(
            f"{len(packet)} bytes returned status {call.returncode} and "
            f"{len(call.stdout)} output bytes, expected status {status} "
            f"and {len(expected or b'')} exact bytes"
        )
    return call.stdout


def offline(binary):
    rng = random.Random(1709)

    def values(size):
        return [rng.uniform(-1.0, 1.0) for _ in range(size)]

    total = 0
    for m, widths in (
        (4, (1, 2)),
        (0, (3, 7, 4)),
        (64, (0, 4, 10)),
        (5, (3, 7, 17, 9)),
        (31, (13, 11, 5, 9, 1)),
        (3, (1,) * 65),
    ):
        k = widths[0]
        x = values(m * k)
        layers = [(a, b, values(a * b), values(b)) for a, b in zip(widths, widths[1:])]
        packet = request(len(layers), m, k, x, payload(layers))
        expected = predict(layers, m, x)[-1][1]
        run(binary, packet, pack(expected))
        total += len(expected)

    # A signed final output, ordered cancellation and the least subnormal.
    scalar = payload([(1, 1, [1.0], [0.0])])
    sample = request(1, 1, 1, [-2.0], scalar)
    run(binary, sample, pack([-2.0]))
    tiny = struct.unpack("<d", struct.pack("<Q", 1))[0]
    run(binary, request(1, 1, 1, [tiny], scalar), pack([tiny]))
    x = [float(2**54), 1.0, -float(2**54), 1.0]
    run(binary, request(1, 1, 4, x, payload([(4, 1, [1.0] * 4, [0.0])])), pack([1.0]))

    maximum = payload([(64, 64, [0.0] * 4096, [0.0] * 64)] * 64)
    full = request(64, 64, 64, [1.0] * 4096, maximum)
    if len(full) != 2163336:
        raise AssertionError("wrong maximum request size")
    run(binary, full, bytes(4096 * 8))
    total += 3 + 4096

    bad = [sample[:i] for i in range(len(sample))]
    bad.extend([sample + b"!", full + b"!", sample + scalar])
    for i in (0, 4, 5, 6, 7, 16, 24, 25):
        changed = bytearray(sample)
        changed[i] = 255
        bad.append(bytes(changed))
    bad.append(request(0, 1, 1, [1.0], b""))
    bad.append(request(1, 1, 0, [], scalar))
    bad.append(request(2, 1, 1, [1.0], scalar + payload([(2, 1, [0.0, 0.0], [0.0])])))
    for x in (float("inf"), float("nan"), 2.0**501):
        bad.append(request(1, 1, 1, [x], scalar))
    for w in (float("nan"), -float("inf"), 2.0**201):
        bad.append(request(1, 1, 1, [1.0], payload([(1, 1, [w], [0.0])])))
    # Both operands are allowed by themselves. Their product exceeds 2^500.
    bad.append(request(1, 1, 1, [2.0**500], payload([(1, 1, [2.0], [0.0])])))
    for packet in bad:
        run(binary, packet, None)

    directory = os.open(Path(__file__).parent, os.O_RDONLY)
    try:
        read = subprocess.run([binary], stdin=directory, capture_output=True, timeout=30)
    finally:
        os.close(directory)
    with open("/dev/full", "wb") as sink:
        write = subprocess.run([binary], input=sample, stdout=sink, timeout=30)
    if read.returncode != 2 or read.stdout or write.returncode != 2:
        raise AssertionError("invalid I/O error response")
    print(f"PRD1 matched {total} binary64 scores, rejected {len(bad)} inputs and handled I/O errors")


def digits(binary, demo):
    data = (demo / "test.csv").read_bytes()
    expected = "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8"
    if hashlib.sha256(data).hexdigest() != expected:
        raise AssertionError("wrong Optdigits test split")
    saved = demo / "digits.bin"
    model = read_model(saved, 120)
    layers = saved.read_bytes()[12:]
    rows = [list(map(int, line.split(b","))) for line in data.splitlines()]
    digest = hashlib.sha256()
    correct = 0
    for start in range(0, len(rows), 64):
        batch = rows[start:start + 64]
        x = [pixel / 16 for row in batch for pixel in row[:-1]]
        packet = request(2, len(batch), 64, x, layers)
        scores = [v for row in batch for v in infer(row[:-1], model)[1]]
        result = run(binary, packet, pack(scores))
        digest.update(result)
        for row, values in zip(batch, struct.iter_unpack("<10d", result), strict=True):
            correct += max(range(10), key=values.__getitem__) == row[-1]
    if (correct, len(rows)) != (1732, 1797):
        raise AssertionError(f"Optdigits accuracy changed to {correct}/{len(rows)}")
    print(f"PRD1 matched {len(rows) * 10} Optdigits scores exactly, {correct}/{len(rows)} correct")
    print(f"Raw test scores SHA-256 {digest.hexdigest()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="proof-enabled predict_net executable")
    parser.add_argument("--digits", type=Path, help="optional examples/classify demo directory")
    args = parser.parse_args()
    offline(args.binary.resolve())
    if args.digits:
        digits(args.binary.resolve(), args.digits)


if __name__ == "__main__":
    main()
