#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Black-box the proof-enabled verifier with independent binary64 transitions."""

import argparse
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile


def words(xs):
    return struct.pack(f"<{len(xs)}d", *xs)


def layer(k, n, w, b):
    return b"BOROSLN1" + bytes([k, n]) + words(w) + words(b)


def reference(m, k, n, x, y, w, b, rate, steps):
    """Explicitly fold in row order with a rounded product before each add."""
    for _ in range(steps):
        dw = [0.0] * (k * n)
        db = [0.0] * n
        for row in range(m):
            for col in range(n):
                acc = 0.0
                for j in range(k):
                    acc = acc + x[row * k + j] * w[j * n + col]
                err = (acc + b[col]) - y[row * n + col]
                for j in range(k):
                    dw[j * n + col] += x[row * k + j] * err
                db[col] += err
        w = [a - rate * (g + g) for a, g in zip(w, dw)]
        b = [a - rate * (g + g) for a, g in zip(b, db)]
    return layer(k, n, w, b)


def batch(m, k, n, x, y, w, b, steps=1, rate=0.125):
    header = struct.pack("<4sBBBBd", b"SGD1", m, k, n, steps, rate)
    after = reference(m, k, n, x, y, w, b, rate, steps)
    return header + layer(k, n, w, b) + words(x) + words(y) + after


def verify(binary, quick=False):
    counts = [0, 0]

    def expect(packet, code=0):
        result = subprocess.run([binary], input=packet, timeout=15, capture_output=True)
        if result.returncode != code or result.stdout or result.stderr:
            raise AssertionError(
                f"{len(packet)} byte packet, expected exit {code}, got {result.returncode}, "
                f"stdout={result.stdout[:160]!r}, stderr={result.stderr[:160]!r}"
            )
        counts[code] += 1

    first = batch(2, 1, 1, [1.0, -1.0], [3.0, -1.0], [0.0], [0.0], 4)
    expect(first)
    expect(first[:-1], 1)
    expect(first + b"x", 1)
    expect(first[:-8] + words([0.0]), 1)
    if quick:
        return

    # These schedules really reach identical parameters. A different rate
    # alone need not change the output, so bind it to the assignment too.
    other = batch(2, 1, 1, [1.0, -1.0], [3.0, -1.0], [0.0], [0.0], 1, 0.234375)
    if first[-26:] != other[-26:]:
        raise AssertionError("the two valid histories should have the same output")
    expect(other)
    for i in range(len(first)):
        expect(first[:i], 1)
    for i in (0, 1, 2, 3, 4, 5, 6, 7, 16, 24, 25, 42 + 7, 58 + 7, *range(len(first)-26, len(first))):
        expect(first[:i] + bytes([first[i] ^ 1]) + first[i+1:], 1)
    for bad in (float("inf"), -float("inf"), float("nan"), -1.0, 2.0**201):
        expect(first[:8] + words([bad]) + first[16:], 1)
    for offset in (26, 34, 42, 50, 58, 66):
        for bad in (float("nan"), float("inf"), 2.0**201):
            expect(first[:offset] + words([bad]) + first[offset+8:], 1)
    # Signed zero must be preserved even when no numerical update is requested.
    zero = batch(1, 1, 1, [0.0], [0.0], [-0.0], [-0.0], 0)
    expect(zero)
    expect(zero[:-8] + words([0.0]), 1)
    expect(b"\x00" * 132133, 1)

    rng = random.Random(20261220)
    shapes = [(0, 0, 1), (4, 0, 1), (0, 2, 2), (2, 1, 1), (6, 7, 4),
              (8, 8, 8), (11, 5, 17), (5, 7, 31), (64, 64, 64)]
    for m, k, n in shapes:
        x, y, w, b = ([rng.uniform(-0.125, 0.125) for _ in range(size)]
                      for size in (m * k, m * n, k * n, n))
        packet = batch(m, k, n, x, y, w, b, 3, 0.03125)
        expect(packet)
        expect(packet[:-1] + bytes([packet[-1] ^ 128]), 1)
        if (m, k, n) == (64, 64, 64):
            if len(packet) != 132132:
                raise AssertionError("bad max packet size")
            expect(packet + b"!", 1)
            with tempfile.TemporaryFile() as f:
                f.write(packet)
                f.seek(0)
                subprocess.run([binary], stdin=f, check=True, timeout=15)
    # A directory descriptor yields a real read error on Linux.
    stream = os.open(".", os.O_RDONLY | os.O_DIRECTORY)
    try:
        status = subprocess.run([binary], stdin=stream, timeout=15, capture_output=True)
        if status.returncode != 2:
            raise AssertionError(f"unexpected read failure status {status.returncode}")
    finally:
        os.close(stream)
    print(f"Rattle verifier accepted {counts[0]} exact packets and rejected {counts[1]} "
          "inconsistent or malformed packets. Read error handling passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verifier", type=Path)
    verify(parser.parse_args().verifier.resolve())
