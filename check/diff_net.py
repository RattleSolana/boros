#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent difference masks, malformed packets and checkpoint localization."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

from sequential import generate, payload

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples/sequential_fit"
sys.path.insert(0, str(ROOT))
from verify.differences import explain


def request(fit, claim):
    return struct.pack("<4sI", b"DIF1", len(claim)) + claim + fit


def check(exe, data, expected):
    run = subprocess.run([exe], input=data, capture_output=True, timeout=30)
    if run.returncode != int(expected is None) or run.stdout != (expected or b"") or run.stderr:
        raise AssertionError((len(data), run.returncode, len(run.stdout), run.stderr))
    return run.stdout


def test(exe):
    rng = random.Random(5936)
    masks = 0
    for data, status in generate()[2]:
        if status:
            continue
        pos = 8
        widths = [data[16]]
        for _ in range(data[4]):
            k, n = data[pos+8:pos+10]
            widths.append(n)
            pos += 10 + 8 * (k + 1) * n
        size = pos - 8
        fit, expected = b"FIT1" + data[4:-size], data[-size:]
        for template in (bytes(size), bytes([255]) * size, rng.randbytes(size)):
            candidate = bytes(a ^ b for a, b in zip(expected, template, strict=True))
            result = check(exe, request(fit, candidate), template)
            report = explain(result, candidate, widths, limit=2)
            if (report["expected_sha256"] != hashlib.sha256(expected).hexdigest()
                    or report["changed_bits"] != sum(v.bit_count() for v in template)
                    or report["changed_bytes"] != sum(bool(v) for v in template)
                    or report["match"] != (template == bytes(size))
                    or len(report["changes"]) + report["omitted_bytes"] != report["changed_bytes"]):
                raise AssertionError("unexpected mask summary")
            masks += 1
    # A single weight and a bias. Verify each possible edited bit, including
    # arbitrary header bytes, sign bits and exponent changes.
    layer = payload([(1, 1, [1.0], [0.0])])
    batch = struct.pack("<4B3d", 1, 1, 1, 0, 0.125, 1.0, 3.0)
    fit = struct.pack("<4sBBH", b"FIT1", 1, 0, 1) + layer + batch
    expected = payload([(1, 1, [1.5], [0.5])])
    for i in range(len(expected)):
        for bit in range(8):
            candidate = bytearray(expected)
            candidate[i] ^= 1 << bit
            mask = bytes(i) + bytes([1 << bit]) + bytes(len(expected) - i - 1)
            result = check(exe, request(fit, candidate), mask)
            answer = explain(result, candidate, (1, 1))["changes"][0]
            field = "header" if i < 10 else ("weight" if i < 18 else "bias")
            if answer["byte_offset"] != i or answer["field"] != field:
                raise AssertionError((i, bit, answer))
            if i >= 10 and answer["bits_in_value"] != [8 * ((i - 10) % 8) + bit]:
                raise AssertionError("wrong bit in parameter")
            masks += 1
    valid = request(fit, expected)
    bad = [valid[:i] for i in range(len(valid))]
    bad += [valid + b"\0", request(fit, expected[:-1]), request(fit, expected + b"\0"),
            request(fit, b""), request(fit[:-1], expected), request(fit + layer, expected)]
    for i in (*range(8), *range(34, 42), 42, 50, 51, 68, 69, 70, 71):
        changed = bytearray(valid)
        changed[i] = 255
        bad.append(changed)
    for data in bad:
        check(exe, data, None)

    # Maximum-size record, with a length that needs all three header bytes.
    stack = payload([(64, 64, [0.0] * 4096, [0.0] * 64)] * 64)
    empty = struct.pack("<4Bd", 0, 64, 64, 0, 0.125)
    big = struct.pack("<4sBBH", b"FIT1", 64, 0, 1) + stack + empty
    check(exe, request(big, stack), bytes(len(stack)))
    with open("/dev/full", "wb") as sink:
        out = subprocess.run([exe], input=valid, stdout=sink, timeout=10)
    fd = os.open(ROOT, os.O_RDONLY)
    try:
        inp = subprocess.run([exe], stdin=fd, capture_output=True, timeout=10)
    finally:
        os.close(fd)
    if out.returncode != 2 or inp.returncode != 2 or inp.stdout:
        raise AssertionError("unexpected I/O error status")
    print(f"DIF1 matched {masks + 1} masks, rejected {len(bad)} inputs and handled both I/O errors")


def digits(exe, directory):
    record = json.loads((DEMO / "diff_net/result.json").read_text())
    # Keep the reference result out of each diagnostic invocation.
    with TemporaryDirectory(prefix="boros-diff-") as temp:
        candidate = Path(temp) / "proposed.bin"
        data = bytearray((directory / "digits.bin").read_bytes())
        for code, name in enumerate(("original", "edited")):
            data[-8] ^= code
            candidate.write_bytes(data)
            run = subprocess.run(
                [sys.executable, "-B", DEMO / "diagnose.py", directory / "train.csv",
                 candidate, "--binary", exe],
                capture_output=True, timeout=300,
            )
            if run.returncode != code or json.loads(run.stdout) != record[name]:
                raise AssertionError((name, run.returncode, run.stderr))
    print("Original and one-bit Optdigits reports reproduced exactly")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--digits", type=Path)
    args = parser.parse_args()
    path = args.binary.resolve(strict=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != (DEMO / "diff_net/verdict.sha256").read_text().strip():
        parser.error("unexpected diagnostic executable")
    test(path)
    if args.digits:
        digits(path, args.digits)


if __name__ == "__main__":
    main()
