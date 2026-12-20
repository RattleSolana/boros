#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare PRM1 with Boros row order, the Optdigits recipe and fixed vectors."""

import argparse
import hashlib
import os
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from boros.data import order
from examples.sequential_fit import digits

HEADER = struct.Struct("<4sHHI")
MODULUS = 2147483647
DIGEST = "7f1d7b736d90469d6a01c5ade56330c8ef5d96789891c3dbb3bcffcc7e49adca"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_pin(path):
    payload = path.read_bytes()
    expected = (HERE / "verdict.sha256").read_text().strip()
    require(hashlib.sha256(payload).hexdigest() == expected, "unexpected PRM1 executable")
    verdict = path.with_suffix(".verdict")
    if verdict.exists():
        require(verdict.read_bytes() == payload, "verdict and executable differ")
    require(not path.with_suffix(".verdict.axioms").exists(), "unexpected additional axioms")


def packet(rows, epochs, seed):
    return HEADER.pack(b"PRM1", rows, epochs, seed)


def run(binary, raw, code=0):
    result = subprocess.run([binary], input=raw, capture_output=True, timeout=10)
    require(result.returncode == code, f"expected exit {code} for {raw.hex()}, got {result.returncode}")
    if code:
        require(not result.stdout, "rejected input leaked a partial result")
    return result.stdout


def workloads():
    yield 1, 1, 1
    yield 1, 8192, MODULUS - 8192
    yield 2, 4, 1
    yield 5, 2, 1709
    yield 64, 3, MODULUS - 3
    for size in (255, 256, 257):
        yield size, 7, 42
    yield 65535, 2, 65536
    yield 128, 8192, 1709
    yield digits.ROWS, digits.EPOCHS, 1709


def rejected():
    valid = packet(5, 2, 1709)
    for end in range(HEADER.size):
        yield valid[:end]
    for i in range(4):
        yield valid[:i] + bytes([valid[i] ^ 1]) + valid[i + 1:]
    yield valid + b"\x00"
    yield valid * 2
    yield packet(0, 1, 1)
    yield packet(1, 0, 1)
    yield packet(1, 8193, 1)
    yield packet(129, 8192, 1)
    yield packet(65535, 17, 1)
    yield packet(1, 1, 0)
    yield packet(1, 1, MODULUS)
    yield packet(1, 2, MODULUS - 1)
    yield packet(1, 1, 0xffffffff)


def check_io(binary):
    valid = packet(5, 2, 1709)
    fd = os.open(HERE, os.O_RDONLY | os.O_DIRECTORY)
    try:
        result = subprocess.run([binary], stdin=fd, capture_output=True, timeout=10)
        require(result.returncode == 2 and not result.stdout, "stdin failure was not reported")
    finally:
        os.close(fd)
    with open("/dev/full", "wb") as full:
        result = subprocess.run([binary], input=valid, stdout=full, timeout=10)
        require(result.returncode == 2, "stdout failure was not reported")

    # The thirteenth byte must reject even when the caller keeps stdin open.
    with subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        try:
            worker.stdin.write(valid + b"x")
            worker.stdin.flush()
            require(worker.wait(timeout=10) == 1, "oversized request accepted")
            require(not worker.stdout.read(), "output before EOF")
        finally:
            if worker.poll() is None:
                worker.kill()


def check_order(binary, rows, epochs, seed):
    reply = run(binary, packet(rows, epochs, seed))
    require(len(reply) == rows * epochs * 2, "unexpected reply length")
    layout = struct.Struct(f"<{rows}H")
    identity = list(range(rows))
    for i, values in enumerate(layout.iter_unpack(reply)):
        require(sorted(values) == identity, f"lost or repeated row at epoch {i}")
        require(list(values) == order(rows, i, seed), f"Boros order mismatch at epoch {i}")
        if rows == digits.ROWS:
            require(list(values) == digits.permutation(i), f"Optdigits mismatch at epoch {i}")
    if rows == digits.ROWS:
        digest = hashlib.sha256(reply).hexdigest()
        require(digest == DIGEST, "Optdigits permutation digest changed")
        print(f"{len(reply):,} Optdigits bytes, SHA-256 {digest}")
    if epochs > 1:
        split = epochs // 2
        first = run(binary, packet(rows, split, seed))
        second = run(binary, packet(rows, epochs - split, seed + split))
        require(first + second == reply, "resuming at an epoch boundary changed row order")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "bazel-bin/examples/permutation/permutation")
    binary = parser.parse_args().binary.resolve()
    check_pin(binary)
    fixed = struct.pack("<10H", 1, 0, 2, 3, 4, 2, 4, 3, 1, 0)
    require(run(binary, packet(5, 2, 1709)) == fixed, "two-epoch fixture changed")
    for count, args in enumerate(workloads(), 1):
        check_order(binary, *args)
    for failures, bad in enumerate(rejected(), 1):
        run(binary, bad, 1)
    check_io(binary)
    print(f"{count} exact schedules, {failures} rejected packets, streaming cap and both I/O errors")


if __name__ == "__main__":
    main()
