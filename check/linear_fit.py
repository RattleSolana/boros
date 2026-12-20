#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the LIN1 worker against ordered binary64 arithmetic and SGD1 replay."""

import argparse
import hashlib
import os
from pathlib import Path
import random
import select
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from check.verify import layer, reference, words
from verify.packet import Batch


def pinned(binary, target):
    expected = (ROOT / target / "verdict.sha256").read_text().strip()
    if hashlib.sha256(binary.read_bytes()).hexdigest() != expected:
        raise AssertionError(f"{binary.name} differs from its pinned verdict")


def check(binary, packet, status, expected=b""):
    result = subprocess.run([binary], input=packet, timeout=30, capture_output=True)
    if result.returncode != status or result.stdout != expected or result.stderr:
        raise AssertionError(
            f"{binary.name} received {len(packet)} bytes, returned {result.returncode} "
            f"with {len(result.stdout)} output bytes, expected {status} "
            f"and {len(expected)} exact bytes"
        )
    return result.stdout


def request(m, k, n, x, y, w, b, steps, rate):
    header = struct.pack("<4sBBBBd", b"LIN1", m, k, n, steps, rate)
    return header + layer(k, n, w, b) + words(x) + words(y)


def unpack_model(model):
    k, n = model[8:10]
    values = struct.unpack_from(f"<{(k + 1) * n}d", model, 10)
    return values[:-n], values[-n:]


def io_checks(worker, packet, expected):
    # Keep the pipe open after the last byte. A complete record alone cannot
    # establish EOF, because another byte could invalidate the request.
    with subprocess.Popen([worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as process:
        for offset in range(0, len(packet), 3):
            process.stdin.write(packet[offset:offset + 3])
            process.stdin.flush()
        if select.select([process.stdout], [], [], 0.1)[0]:
            raise AssertionError("worker produced output or exited before EOF")
        output, error = process.communicate(timeout=30)
        if process.returncode or error or output != expected:
            raise AssertionError("split request failed after EOF")

    directory = os.open(ROOT, os.O_RDONLY | os.O_DIRECTORY)
    try:
        failed_read = subprocess.run([worker], stdin=directory, timeout=30, capture_output=True)
    finally:
        os.close(directory)
    with open("/dev/full", "wb") as sink:
        failed_write = subprocess.run([worker], input=packet, stdout=sink, timeout=30)
    if failed_read.returncode != 2 or failed_read.stdout or failed_write.returncode != 2:
        raise AssertionError("incorrect I/O failure response")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("verifier", type=Path)
    args = parser.parse_args()
    worker, verifier = args.worker.resolve(), args.verifier.resolve()
    pinned(worker, "examples/linear_fit")
    pinned(verifier, "verify")
    accepted = 0

    def run(m, k, n, x, y, w, b, steps=3, rate=0.03125):
        nonlocal accepted
        raw = request(m, k, n, x, y, w, b, steps, rate)
        expected = reference(m, k, n, x, y, w, b, rate, steps)
        actual = check(worker, raw, 0, expected)
        batch = Batch(m, k, n, words(x), words(y))
        claim = batch.packet(layer(k, n, w, b), actual, steps, rate)
        if claim != b"SGD1" + raw[4:] + actual:
            raise AssertionError("worker and verifier formats diverged")
        check(verifier, claim, 0)
        damaged = bytearray(claim)
        damaged[-8] ^= 1
        check(verifier, damaged, 1)
        accepted += 1
        return actual

    line = (2, 1, 1, [1.0, -1.0], [3.0, -1.0], [0.0], [0.0], 4, 0.125)
    packet = request(*line)
    expected = run(*line)
    if expected != layer(1, 1, [1.875], [0.9375]):
        raise AssertionError("four-step example changed")
    io_checks(worker, packet, expected)

    # Capture edge cases where numerical equality alone would lose information.
    tiny = float.fromhex("0x1p-1074")
    run(1, 1, 1, [0.0], [0.0], [-0.0], [tiny], 0, -0.0)
    run(1, 1, 1, [1.0], [1.0], [0.0], [0.0], 255, 0.125)
    run(4, 1, 1, [1.0] * 4, [2.0**54, 1.0, -(2.0**54), 1.0], [0.0], [0.0], 1, 0.5)
    run(1, 1, 1, [1.0], [1.0], [0.0], [0.0], 1, 2.0**130)
    rng = random.Random(3701)

    def values(size):
        return [rng.uniform(-0.25, 0.25) for _ in range(size)]

    for m, k, n in ((0, 0, 1), (0, 3, 2), (5, 0, 4), (3, 2, 3), (7, 9, 17),
                    (6, 5, 31), (64, 64, 64)):
        x, y, w, b = (values(size) for size in (m * k, m * n, k * n, n))
        run(m, k, n, x, y, w, b)

    # Three unequal output shards receive every input row in the original
    # order. Interleave their complete weight rows and then their bias rows.
    m, k, n = 11, 5, 17
    x, y, w, b = (values(size) for size in (m * k, m * n, k * n, n))
    whole = run(m, k, n, x, y, w, b, 7)
    prefix = run(m, k, n, x, y, w, b, 3)
    resumed = run(m, k, n, x, y, *unpack_model(prefix), 4)
    parts = []
    for lo, hi in ((0, 5), (5, 11), (11, 17)):
        sub_y = [y[i * n + j] for i in range(m) for j in range(lo, hi)]
        sub_w = [w[i * n + j] for i in range(k) for j in range(lo, hi)]
        parts.append(run(m, k, hi - lo, x, sub_y, sub_w, b[lo:hi], 7))
    merged = bytearray(b"BOROSLN1" + bytes([k, n]))
    for row in range(k + 1):
        for part in parts:
            stride = part[9] * 8
            merged += part[10 + row * stride:10 + (row + 1) * stride]
    if not whole == resumed == merged:
        raise AssertionError("partitioned or resumed result differs from the full fit")

    invalid = [packet[:i] for i in range(len(packet))]
    invalid.extend([packet + b"!", b"SGD1" + packet[4:] + expected, bytes(98843)])
    for offset in (0, 1, 2, 3, 4, 5, 6, 16, 24, 25):
        damaged = bytearray(packet)
        damaged[offset] = 255
        invalid.append(bytes(damaged))
    for offset in (8, 26, 34, 42, 50, 58, 66):
        for bad in (float("inf"), float("nan"), 2.0**201):
            invalid.append(packet[:offset] + words([bad]) + packet[offset + 8:])
    invalid.append(packet[:8] + words([-1.0]) + packet[16:])
    # Same byte count, valid starting layer, wrong shape for this assignment.
    invalid.append(packet[:24] + bytes([0, 2]) + packet[26:])
    # The first update succeeds. The second exceeds the parameter bound.
    invalid.append(request(1, 1, 1, [1.0], [1.0], [0.0], [0.0], 2, 2.0**130))
    # A zero rate still requires every intermediate to stay admissible.
    invalid.append(request(1, 1, 1, [2.0**200], [0.0], [2.0**200], [0.0], 1, 0.0))
    for raw in invalid:
        check(worker, raw, 1)
    print(f"LIN1 matched {accepted} ordered Python fits and SGD1 replays")
    print(f"Rejected {len(invalid)} invalid requests and {accepted} one-bit claim changes")
    print("Three-shard reassembly, 3 + 4 step resume, EOF and I/O failures passed")


if __name__ == "__main__":
    main()
