#!/usr/bin/env python3
"""Smoke-check the real (unproved) x86 example binaries against known results."""

import argparse
import math
import re
import struct
import subprocess
import tempfile
from pathlib import Path


def run(path):
    return subprocess.run(
        [str(path.resolve())], check=True, capture_output=True, text=True
    ).stdout.splitlines()


def values(lines, prefix, expected):
    matches = [
        line
        for line in lines
        if line.startswith(prefix) and re.match(r"[-+0-9.]", line[len(prefix) :])
    ]
    if len(matches) != 1:
        raise AssertionError(f"expected one {prefix!r} line, got {matches!r}")
    if re.search(r"(?i)(?<![a-z])(?:nan|inf(?:inity)?)(?![a-z])", matches[0][len(prefix) :]):
        raise AssertionError(f"{prefix}: non-finite output")
    numbers = [
        float(x)
        for x in re.findall(
            r"(?<![a-zA-Z])[-+]?(?:\d+\.\d*|\d+)(?:[eE][-+]?\d+)?", matches[0][len(prefix) :]
        )
    ]
    if len(numbers) != len(expected) or any(
        not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in zip(numbers, expected)
    ):
        raise AssertionError(f"{prefix}: got {numbers}, expected {expected}")


def adam_scalar(target, curvature):
    # On x = [-2, -1, 0, 1, 2], sum(x) = 0. The loss separates into
    # 10*(w-2)^2 + 5*(b-1)^2, so neither a graph nor matrix code is needed.
    value = first = second = 0.0
    for step in range(1, 251):
        gradient = curvature * (value - target)
        first = 0.9 * first + 0.1 * gradient
        second = 0.999 * second + 0.001 * gradient**2
        corrected = first / (1 - 0.9**step)
        scale = math.sqrt(second / (1 - 0.999**step))
        value -= 0.05 * corrected / (scale + 1e-8)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary_dir", type=Path)
    args = parser.parse_args()
    demo = run(args.binary_dir / "demo")
    for prefix, expected in [
        ("2x2 scalar ", [19, 22, 43, 50]),
        ("2x2 wide   ", [19, 22, 43, 50]),
        ("2x3 scalar ", [58, 64, 139, 154]),
        ("2x3 wide   ", [58, 64, 139, 154]),
    ]:
        values(demo, prefix, expected)
    train = run(args.binary_dir / "train")
    values(train, "line sse at zero ", [83])
    values(train, "linear+relu ", [2, 3, 4, 5])
    values(train, "adam two steps ", [0.5, 0.375, 0.1875])
    values(train, "layer norm ", [2, -1])
    values(train, "layer norm step gamma ", [1, 3.5, -1, 2])
    auto = run(args.binary_dir / "autodiff_example")
    w, b = adam_scalar(2, 20), adam_scalar(1, 10)
    values(auto, "weight ", [w])
    values(auto, "bias ", [b])
    values(auto, "sse ", [10 * (w - 2) ** 2 + 5 * (b - 1) ** 2])
    with tempfile.TemporaryDirectory(prefix="boros-example-") as tmp:
        model = Path(tmp) / "model.bin"
        example = str((args.binary_dir / "linear_example").resolve())
        result = subprocess.run([example, str(model)], check=True, capture_output=True, text=True)
        lines = result.stdout.splitlines()
        weight, bias = 0.0, 0.0
        for _ in range(100):
            residuals = [x * weight + bias - 2.0 * x for x in (1.0, 2.0, 3.0)]
            weight -= 0.01 * (2.0 * sum(x * e for x, e in zip((1.0, 2.0, 3.0), residuals)))
            bias -= 0.01 * (2.0 * sum(residuals))
        predictions = [x * weight + bias for x in (1.0, 2.0, 3.0)]
        matches = [line for line in lines if line.startswith("predictions: ")]
        if len(matches) != 1:
            raise AssertionError(f"expected one prediction line: {lines!r}")
        payload = matches[0][len("predictions: ") :]
        if not payload.startswith("[") or not payload.endswith("]"):
            raise AssertionError(f"bad prediction format: {payload!r}")
        actual = [float(v.strip()) for v in payload[1:-1].split(",")]
        if len(actual) != 3 or any(
            not math.isfinite(a) or not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
            for a, b in zip(actual, predictions)
        ):
            raise AssertionError(f"predictions {actual!r}, expected {predictions!r}")
        saved = model.read_bytes()
        if len(saved) != 26 or saved[:10] != b"BOROSLN1\x01\x01":
            raise AssertionError("incorrect checkpoint header or length")
        parameters = struct.unpack("<2d", saved[10:])
        if any(
            not math.isfinite(a) or not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
            for a, b in zip(parameters, (weight, bias))
        ):
            raise AssertionError(
                f"checkpoint parameters {parameters!r}, expected {(weight, bias)!r}"
            )
        again = subprocess.run([example, str(model)], capture_output=True, text=True)
        if (
            again.returncode == 0
            or "saving checkpoint:" not in again.stderr
            or model.read_bytes() != saved
        ):
            raise AssertionError("existing checkpoint was replaced or accepted")
        for command in ([example], [example, str(model), "extra"]):
            invalid = subprocess.run(command, capture_output=True, text=True)
            if invalid.returncode != 2 or "usage:" not in invalid.stderr:
                raise AssertionError(
                    f"invalid arguments accepted: {command!r}, {invalid.returncode}, {invalid.stderr!r}"
                )
            if model.read_bytes() != saved:
                raise AssertionError("invalid arguments modified the checkpoint")
    print("unproved binary smoke checks passed")


if __name__ == "__main__":
    main()
