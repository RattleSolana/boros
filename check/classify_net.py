#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare the CLS1 executable with scalar predictions and per-batch counts."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess

from classify import checkpoint, infer, read_model, require
from sequential import pack, payload, predict

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
LIMIT = 2163400


def request(depth, rows, width, features, layers, refs=b""):
    header = struct.pack("<4s4B", b"CLS1", depth, rows, width, len(refs))
    return header + refs + pack(features) + layers


def run(binary, packet, expected):
    result = subprocess.run([binary], input=packet, capture_output=True, timeout=30)
    status = int(expected is None)
    if result.returncode != status or result.stdout != (expected or b"") or result.stderr:
        raise AssertionError(
            f"CLS1 {len(packet)} bytes, prefix {packet[:16].hex()}, expected status {status} "
            f"and {expected!r}, got {result.returncode}, {result.stdout[:66]!r}, {result.stderr[:128]!r}"
        )
    return result.stdout


def winners(scores, n):
    # Python's max returns the first maximum, including ties at negative scores.
    rows = [scores[i:i + n] for i in range(0, len(scores), n)]
    return bytes(max(range(n), key=row.__getitem__) for row in rows)


def both_modes(binary, depth, width, x, layers, labels, refs):
    hits = sum(a == b for a, b in zip(labels, refs, strict=True))
    args = depth, len(labels), width, x, layers
    run(binary, request(*args), labels)
    return run(binary, request(*args, refs), labels + bytes([hits]))


def ordinary(binary):
    tiny = math.ulp(0.0)
    # Exact expected winners independent of the network reference.
    for bias, winner in (
        ([-3.0, -2.0, -2.0, -5.0], 1),
        ([-0.0, 0.0, -0.0], 0),
        ([1.0, math.nextafter(1.0, math.inf), 1.0], 1),
        ([-tiny, 0.0, tiny], 2),
        ([0.0] * 63 + [2.0**200], 63),
    ):
        layer = payload([(1, len(bias), [0.0] * len(bias), bias)])
        both_modes(binary, 1, 1, [0.0], layer, bytes([winner]), b"\0")

    # The final value of the ordered dot is 1. A pairwise reduction gives 0.
    x = [2.0**54, 1.0, -2.0**54, 1.0]
    layer = payload([(4, 2, [0.0, 1.0] * 4, [0.5, 0.0])])
    both_modes(binary, 1, 4, x, layer, b"\1", b"\1")
    layer = payload([(1, 2, [-1.0, 1.0], [0.0, 0.0])])
    both_modes(binary, 1, 1, [-2.0**500, 0.0, 2.0**500], layer, b"\0\0\1", b"\1\1\0")

    rng = random.Random(2117)

    def values(count):
        return [rng.uniform(-1.0, 1.0) for _ in range(count)]

    for n in range(2, 65):
        m = 1 + (17 * n) % 64
        widths = (1 + n % 11, 7, 3, n)
        x = values(m * widths[0])
        stack = [(a, b, values(a * b), values(b)) for a, b in zip(widths, widths[1:])]
        labels = winners(predict(stack, m, x)[-1][1], n)
        refs = bytes((label + i % 2) % n for i, label in enumerate(labels))
        both_modes(binary, len(stack), widths[0], x, payload(stack), labels, refs)

    # All classes win once. Test every possible match count with identical scores.
    eye = [float(i == j) for i in range(64) for j in range(64)]
    identity = payload([(64, 64, eye, [0.0] * 64)])
    labels = bytes(range(64))
    for hits in range(65):
        refs = labels[:hits] + bytes((i + 1) % 64 for i in range(hits, 64))
        run(binary, request(1, 64, 64, eye, identity, refs), labels + bytes([hits]))
    largest = request(64, 64, 64, eye, identity * 64, labels)
    require(len(largest) == LIMIT, "incorrect CLS1 size limit")
    run(binary, largest, labels + b"\x40")
    return largest


def rejected(sample, largest):
    for end in range(len(sample)):
        yield sample[:end]
    yield sample + b"!"
    yield sample * 2
    yield largest + b"!"
    for i in range(8):
        yield sample[:i] + b"\xff" + sample[i + 1:]
    for i in (0, 1, 2):
        # A label equal to the output width is invalid, including the last row.
        yield sample[:8+i] + b"\x02" + sample[9+i:]
    layer = payload([(1, 2, [-1.0, 1.0], [0.0, 0.0])])
    for size in (1, 2, 4):
        yield request(1, 3, 1, [-1, 0, 1], layer, bytes(size))
    yield request(0, 1, 1, [1], b"")
    yield request(1, 0, 1, [], layer)
    yield request(1, 65, 1, [0] * 65, layer)
    yield request(1, 1, 0, [], payload([(0, 2, [], [1, 2])]))
    yield request(1, 1, 65, [1] * 65, payload([(65, 2, [0] * 130, [0, 0])]))
    yield request(1, 1, 2, [1, 2], layer)
    yield request(2, 1, 1, [1], layer * 2)
    yield request(65, 1, 1, [1], payload([(1, 1, [1], [0])]) * 64 + layer)
    for n in (0, 1, 65):
        yield request(1, 1, 1, [1], payload([(1, n, [1] * n, [0] * n)]))
    for i in range(10):
        yield request(1, 1, 1, [1], layer[:i] + b"\xff" + layer[i+1:])
    for bad in (math.nan, math.inf, -math.inf, math.nextafter(2.0**500, math.inf)):
        yield request(1, 1, 1, [bad], layer)
    for bad in (math.nan, math.inf, -math.inf, math.nextafter(2.0**200, math.inf)):
        yield request(1, 1, 1, [1], payload([(1, 2, [0, bad], [0, 0])]))
        yield request(1, 1, 1, [1], payload([(1, 2, [0, 0], [0, bad])]))
    # An out-of-domain intermediate must fail even if the next layer ignores it.
    first = payload([(1, 1, [2.0], [0])])
    final = payload([(1, 2, [0, 0], [0, 1])])
    yield request(2, 1, 1, [2.0**500], first + final)


def offline(binary):
    # A literal labelled packet, built without the shared request or layer helpers.
    sample = (b"CLS1\x01\x03\x01\x03\x00\x01\x01" + struct.pack("<3d", -1, 0, 1)
              + b"BOROSLN1\x01\x02" + struct.pack("<4d", -1, 1, 0, 0))
    run(binary, sample, b"\x00\x00\x01\x02")
    largest = ordinary(binary)
    for failures, packet in enumerate(rejected(sample, largest), 1):
        run(binary, packet, None)
    fd = os.open(EXAMPLES, os.O_RDONLY | os.O_DIRECTORY)
    try:
        read = subprocess.run([binary], stdin=fd, capture_output=True, timeout=30)
    finally:
        os.close(fd)
    with open("/dev/full", "wb") as sink:
        write = subprocess.run([binary], input=sample, stdout=sink, timeout=30)
    require(read.returncode == 2 and not read.stdout and write.returncode == 2, "wrong I/O status")
    print(f"CLS1 matched 2–64 classes and 0–64 hits, rejected {failures} inputs and handled I/O errors")


def digits(binary, directory):
    record = json.loads((EXAMPLES / "sequential_fit/one_bit.json").read_text())
    data = (directory / "test.csv").read_bytes()
    require(hashlib.sha256(data).hexdigest() == record["test_sha256"], "wrong Optdigits test split")
    rows = [list(map(int, line.split(b","))) for line in data.splitlines()]
    saved = directory / "digits.bin"
    first, (weights, bias) = read_model(saved, 120)
    original = saved.read_bytes()[12:]
    predictions = []
    for edit in (0, 1):
        raw = bytearray(original)
        raw[-8] ^= edit
        last = struct.unpack_from("<d", raw, len(raw) - 8)[0]
        model = first, (weights, (*bias[:-1], last))
        require(checkpoint(model, 120)[12:] == raw, "expected a one-bit bias edit")
        require(hashlib.sha256(raw).hexdigest() == record["replays"][edit]["parameter_sha256"],
                "unexpected model")
        scores = hashlib.sha256()
        received = bytearray()
        correct = 0
        for start in range(0, len(rows), 64):
            batch = rows[start:start + 64]
            x = [v / 16 for row in batch for v in row[:-1]]
            refs = bytes(row[-1] for row in batch)
            values = [score for row in batch for score in infer(row[:-1], model)[1]]
            scores.update(pack(values))
            reply = both_modes(binary, 2, 64, x, raw, winners(values, 10), refs)
            received.extend(reply[:-1])
            correct += reply[-1]
        require(scores.hexdigest() == record["scores_sha256"][edit], "unexpected scalar scores")
        require((correct, len(received)) == (1732, 1797), "wrong number of correct predictions")
        predictions.append(received)
    require(predictions[0] == predictions[1], "one-bit edit changed predicted labels")
    print("CLS1 matched all 1,797 scalar labels before and after the edit, 1,732 correct in both runs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="proof-enabled classify_net executable")
    parser.add_argument("--digits", type=Path, help="optional UCI Optdigits demo directory")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    pin = (EXAMPLES / "classify_net/verdict.sha256").read_text().strip()
    require(hashlib.sha256(binary.read_bytes()).hexdigest() == pin, "unexpected CLS1 executable")
    verdict = binary.with_suffix(".verdict")
    if verdict.exists():
        require(verdict.read_bytes() == binary.read_bytes(), "CLS1 verdict differs")
    require(not binary.with_suffix(".verdict.axioms").exists(), "unexpected axiom list")
    offline(binary)
    if args.digits:
        digits(binary, args.digits)


if __name__ == "__main__":
    main()
