#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the pinned IDX1 verdict on synthetic requests and an optional digit schedule."""

import argparse
import hashlib
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from examples.indexed_fit import packet
from examples.sequential_fit import digits


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pin(binary, digest):
    expected = digest.read_text().strip()
    actual = hashlib.sha256(binary.read_bytes()).hexdigest()
    require(expected == actual, f"{binary.name} differs from its pinned verdict")
    verdict = binary.with_suffix(".verdict")
    if verdict.exists():
        require(verdict.read_bytes() == binary.read_bytes(), "Verdict differs from published bytes")
    require(not binary.with_suffix(".verdict.axioms").exists(), "Unexpected additional axioms")


def run(binary, data, code=0):
    result = subprocess.run([binary], input=data, capture_output=True, timeout=60)
    require(result.returncode == code, f"{binary.name}: expected exit {code}, saw {result.returncode}")
    if code:
        require(not result.stdout, "Rejected input leaked a partial result")
    return result.stdout


def model(k, n, params):
    return packet.MODEL.pack(b"BOROSLN1", k, n) + struct.pack(f"<{len(params)}d", *params)


def product(x, w, m, k, n):
    out = [0.0] * (m * n)
    for i in range(m):
        for t in range(k):
            for j in range(n):
                out[i * n + j] += x[i * k + t] * w[t * n + j]
    return out


def transpose(a, m, n):
    return [a[i * n + j] for j in range(n) for i in range(m)]


def reference(layers, inputs, targets, updates):
    # Compute each scalar dot in ascending reduction order. Keep the old
    # parameters until their contribution to the preceding layer is known.
    current = list(layers)
    for order, rate in updates:
        m = len(order)
        x = [v for i in order for v in inputs[i]]
        y = [v for i in order for v in targets[i]]
        saved = []
        for k, n, params in current:
            dot = product(x, params, m, k, n)
            z = [v + params[k * n + i % n] for i, v in enumerate(dot)]
            saved.append((x, z))
            x = [0.0 if v < 0.0 else v for v in z]
        residual = [p - t for p, t in zip(saved[-1][1], y, strict=True)]
        up = [v + v for v in residual]
        for layer in reversed(range(len(current))):
            k, n, params = current[layer]
            x, z = saved[layer]
            if layer != len(current) - 1:
                up = [g if v > 0.0 else 0.0 for v, g in zip(z, up, strict=True)]
            dw = product(transpose(x, m, k), up, k, m, n)
            db = product([1.0] * m, up, 1, m, n)
            if layer:
                up = product(up, transpose(params, k, n), m, n, k)
            updated = [p - rate * g for p, g in zip(params, dw + db, strict=True)]
            current[layer] = (k, n, updated)
    return b"".join(model(*layer) for layer in current)


def expanded(layers, inputs, targets, updates):
    """Original FIT1 frames for the same sequence of complete examples."""
    out = bytearray(struct.pack("<4sBBH", b"FIT1", len(layers), 0, len(updates)))
    out.extend(b"".join(layers))
    k, n = len(inputs[0]), len(targets[0])
    for order, rate in updates:
        out.extend(struct.pack("<BBBBd", len(order), k, n, 0, rate))
        for data, width in ((inputs, k), (targets, n)):
            for i in order:
                out.extend(struct.pack(f"<{width}d", *data[i]))
    return bytes(out)


def workloads():
    one = [(1, 1, [0.0, 0.0])]
    yield one, [[1.0]], [[1.0]], [([0], 0.125)]
    yield [(0, 2, [-0.0, 0.25])], [[], []], [[0.5, 1.0], [2.0, -1.0]], [
        ([1, 0, 1], 0.0625), ([0], -0.0),
    ]
    stack = [(2, 3, [0.5, -0.75, 0.0, 0.125, 0.25, -0.5, 0.25, 0.0, 0.125]),
             (3, 2, [-0.25, 0.25, 0.5, -0.25, 0.5, 0.625, -0.125, 0.0])]
    yield stack, [[-1.0, 0.25], [0.0, -0.5], [1.0, 0.75]], [
        [0.5, -0.5], [-1.0, 0.75], [0.0, 0.25],
    ], [([1, 2, 0, 1], 0.03125), ([2, 0], 0.0123), ([1], 0.125)]
    # Both bytes of the index matter. The last row is used twice.
    yield one, [[(i % 31 - 15) / 16] for i in range(65535)], [
        [(i % 13 - 6) / 8] for i in range(65535)
    ], [([65534, 32768, 256, 255, 0, 65534], 0.0625)]
    yield [(64, 64, [0.0] * 4160)], [[(i - 32) / 64 for i in range(64)]], [
        [(i % 13 - 6) / 8 for i in range(64)]
    ], [([0] * 64, 0.01)]
    yield [(1, 1, [1.0, 0.0])] * 64, [[1.0]], [[0.5]], [([0], 0.001)]
    yield one, [[1.0]], [[1.0]], [([0], 0.125)] * 8192


def rejected_packets():
    layer = model(1, 1, [0.0, 0.0])
    valid = packet.encode([layer], [[1.0], [0.0]], [[2.0], [3.0]], [([0], 0.125)])
    for end in range(len(valid)):
        yield valid[:end]
    yield valid + b"\x00"
    for offset, value in (
        (0, 70), (3, 50), (4, 0), (4, 65), (5, 1), (6, 0), (7, 33), (8, 0),
        (10, 65), (11, 0), (11, 65), (12, 0), (20, 65), (21, 0),
        (-12, 0), (-12, 65), (-11, 1), (-2, 2), (-1, 1),
    ):
        bad = bytearray(valid)
        bad[offset] = value
        yield bad
    # Nonfinite inputs, initial parameters, targets, and even unused rows.
    for value in (math.nan, math.inf, -math.inf, 2.0**501):
        for offset in (22, 30, 38, 46, 54, 62, 72):
            bad = bytearray(valid)
            struct.pack_into("<d", bad, offset, value)
            yield bad
    bad = bytearray(valid)
    struct.pack_into("<d", bad, 72, -0.1)
    yield bad
    # The second batch fails after the first step succeeded.
    late = packet.encode([layer], [[1.0], [1.0]], [[2.0], [2.0**201]],
                         [([0], 0.125), ([1], 1.0)])
    yield late
    yield late[:-2] + b"\x02\x00"


def check_encoder():
    layer = model(1, 1, [0.0, 0.0])
    single = [[1.0]]
    for layers, x, y, updates in (
        ([], single, single, [([0], 0.1)]),
        ([layer], [], [], [([0], 0.1)]),
        ([layer], single, [], [([0], 0.1)]),
        ([layer], single, single, []),
        ([layer], single, single, [([], 0.1)]),
        ([layer], single, single, [([0] * 65, 0.1)]),
        ([layer], single, single, [([0], 0.1)] * 8193),
        ([layer], single, single, [([1], 0.1)]),
        ([layer], single, single, [([-1], 0.1)]),
        ([layer], single, single, [([True], 0.1)]),
        ([layer], single, single, [([0], math.nan)]),
        ([layer], [[math.inf]], single, [([0], 0.1)]),
        ([layer], [[1.0, 2.0]], single, [([0], 0.1)]),
        ([layer[:-1]], single, single, [([0], 0.1)]),
    ):
        try:
            packet.encode(layers, x, y, updates)
        except ValueError:
            continue
        raise AssertionError("encoder accepted invalid data")


def check_io(binary, valid):
    fd = os.open(HERE, os.O_RDONLY | os.O_DIRECTORY)
    try:
        result = subprocess.run([binary], stdin=fd, capture_output=True, timeout=10)
        require(result.returncode == 2 and not result.stdout, "read error was not reported")
    finally:
        os.close(fd)
    with open("/dev/full", "wb") as full:
        result = subprocess.run([binary], input=valid, stdout=full, timeout=10)
        require(result.returncode == 2, "write error was not reported")


def check_limit(binary, extra=0):
    # Supply one byte past the cap, keeping stdin open. A length check that
    # waited for EOF would hang and fail the timeout.
    limit = 12 + 64 * 33290 + 65535 * 1024 + 8192 * 138 + extra
    with subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        try:
            block = bytes(65536)
            for _ in range(limit // len(block)):
                process.stdin.write(block)
            process.stdin.write(bytes(limit % len(block) + 1))
            process.stdin.flush()
            require(process.wait(timeout=20) == 1, "oversize request accepted")
            require(not process.stdout.read(), "output before EOF")
        finally:
            if process.poll() is None:
                process.kill()


def envelope(claim, request):
    return struct.pack("<4sI", b"IVR1", len(claim)) + claim + request


def check_claim(verifier, request, expected, *, first=False):
    valid = envelope(expected, request)
    require(not run(verifier, valid), "accepted replay wrote unexpected output")
    # Include headers and low mantissa bits. Rejection must reach the verifier.
    for offset in (0, 8, 10, len(expected) // 2, len(expected) - 1):
        bad = bytearray(valid)
        bad[8 + offset] ^= 1
        run(verifier, bad, 1)
    if first:
        for end in range(len(valid)):
            run(verifier, valid[:end], 1)
        for offset in range(8):
            bad = bytearray(valid)
            bad[offset] ^= 1
            run(verifier, bad, 1)
        for claim in (b"", expected[:-1], expected + b"x"):
            run(verifier, envelope(claim, request), 1)
        for bad in (valid + b"x", valid * 2, request):
            run(verifier, bad, 1)
        fd = os.open(HERE, os.O_RDONLY | os.O_DIRECTORY)
        try:
            result = subprocess.run([verifier], stdin=fd, capture_output=True, timeout=10)
            require(result.returncode == 2 and not result.stdout, "missing replay read error")
        finally:
            os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path,
                        default=ROOT / "bazel-bin/examples/indexed_fit/indexed_fit")
    parser.add_argument("--fit1", type=Path, help="also compare the original train_net executable")
    parser.add_argument("--verify", type=Path, help="test the IVR1 indexed replay executable")
    parser.add_argument("--limit", action="store_true", help="exercise the 70 MB input cap")
    parser.add_argument("--training", type=Path, help="official Optdigits train.csv")
    parser.add_argument("--candidate", type=Path, help="120-epoch BOROSDG1 model")
    args = parser.parse_args()
    if bool(args.training) != bool(args.candidate):
        parser.error("supply --training and --candidate together")
    pin(args.binary, HERE / "verdict.sha256")
    if args.fit1:
        pin(args.fit1, HERE.parent / "sequential_fit/train_net/verdict.sha256")
    if args.verify:
        pin(args.verify, HERE.parent / "indexed_verify_net/verdict.sha256")
    check_encoder()
    cases = 0
    for layers, inputs, targets, updates in workloads():
        records = [model(*l) for l in layers]
        request = packet.encode(records, inputs, targets, updates)
        actual = run(args.binary, request)
        expected = reference(layers, inputs, targets, updates)
        require(expected == actual, f"ordered Python mismatch at case {cases}")
        if args.verify:
            check_claim(args.verify, request, actual, first=not cases)
        if not cases:
            check_io(args.binary, request)
        if args.fit1:
            fit = expanded(records, inputs, targets, updates)
            require(run(args.fit1, fit) == actual, f"FIT1 mismatch at case {cases}")
        cases += 1
    failures = 0
    for bad in rejected_packets():
        run(args.binary, bad, 1)
        if args.verify:
            run(args.verify, envelope(model(1, 1, [0.5, 0.5]), bad), 1)
        failures += 1
    if args.limit:
        check_limit(args.binary)
        if args.verify:
            check_limit(args.verify, 8 + 64 * 33290)
        failures += 1
    print(f"{cases} exact schedules, {failures} rejected packets, both I/O error paths")
    if args.training:
        with args.candidate.open("rb") as stream:
            model_bytes = stream.read(38513)
        header = struct.pack("<8sI", b"BOROSDG1", digits.EPOCHS)
        require(len(model_bytes) == 38512 and model_bytes[:12] == header, "invalid digit model")
        request = packet.optdigits(args.training)
        result = run(args.binary, request)
        require(result == model_bytes[12:], "Optdigits checkpoint mismatch")
        if args.verify:
            check_claim(args.verify, request, result)
        print(f"{len(request):,} IDX1 bytes, {digits.UPDATES:,} updates, "
              f"all {len(result):,} checkpoint bytes match")


if __name__ == "__main__":
    main()
