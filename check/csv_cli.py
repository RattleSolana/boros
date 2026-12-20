#!/usr/bin/env python3
"""Black-box tests of the experimental unproved `boros` CSV CLI.

Usage: python3 check/csv_cli.py /absolute/path/to/boros
Runs only local files in a temporary directory. No network or builds.
"""

import argparse
import math
import struct
import subprocess
import tempfile
from pathlib import Path

TIMEOUT_SECONDS = 10


def call(binary, *args):
    try:
        return subprocess.run(
            [str(binary), *(str(a) for a in args)],
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(f"CLI timed out: {args!r}") from exc


def close(actual, expected, label):
    if len(actual) != len(expected) or any(
        not math.isfinite(a) or not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
        for a, b in zip(actual, expected)
    ):
        raise AssertionError(f"{label}: {actual!r} != {expected!r}")


def predict(xs, w, b):
    k, n = len(xs[0]), len(b)
    result = []
    for x in xs:
        row = []
        for j in range(n):
            acc = 0.0
            for t in range(k):
                acc += x[t] * w[t * n + j]
            row.append(acc + b[j])
        result.append(row)
    return result


def train(xs, ys, w, b, steps, lr):
    m, k, n = len(xs), len(xs[0]), len(b)
    w, b = list(w), list(b)

    def loss():
        return sum(
            (p - y) ** 2
            for row_p, row_y in zip(predict(xs, w, b), ys)
            for p, y in zip(row_p, row_y)
        )

    before = loss()
    for _ in range(steps):
        pred = predict(xs, w, b)
        err = [[pred[i][j] - ys[i][j] for j in range(n)] for i in range(m)]
        grad_w = []
        for t in range(k):
            for j in range(n):
                acc = 0.0
                for i in range(m):
                    acc += xs[i][t] * err[i][j]
                grad_w.append(acc + acc)
        grad_b = []
        for j in range(n):
            acc = 0.0
            for i in range(m):
                acc += err[i][j]
            grad_b.append(acc + acc)
        w = [v - lr * g for v, g in zip(w, grad_w)]
        b = [v - lr * g for v, g in zip(b, grad_b)]
    return w, b, before, loss()


def verify_fit_output(process, before, after, label):
    if process.returncode != 0:
        raise AssertionError(f"{label}: exit {process.returncode}: {process.stderr!r}")
    lines = process.stdout.splitlines()
    if len(lines) != 2:
        raise AssertionError(f"{label}: expected exactly two lines, got {lines!r}")
    values = []
    for line, name in zip(lines, ("sse_before", "sse_after")):
        parts = line.split()
        if len(parts) != 2 or parts[0] != name:
            raise AssertionError(f"{label}: invalid output {line!r}")
        values.append(float(parts[1]))
    close(values, [before, after], label)


def decode_checkpoint(path, k, n, w, b):
    raw = path.read_bytes()
    if len(raw) != 10 + 8 * (k * n + n) or raw[:10] != b"BOROSLN1" + bytes([k, n]):
        raise AssertionError(f"bad checkpoint header/length: {raw[:10]!r}, {len(raw)}")
    close(
        list(struct.unpack("<" + "d" * (k * n + n), raw[10:])),
        w + b,
        "independent checkpoint decode",
    )
    return raw


def verify_inspect(binary, path, k, n, w, b):
    result = call(binary, "inspect", path)
    if result.returncode != 0:
        raise AssertionError(f"inspect failed: {result.stderr!r}")
    lines = result.stdout.splitlines()
    if len(lines) != 4 or lines[0] != f"inputs {k}" or lines[1] != f"outputs {n}":
        raise AssertionError(f"bad inspect output: {lines!r}")
    for line, name, expected in zip(lines[2:], ("weights", "bias"), (w, b)):
        parts = line.split()
        if not parts or parts[0] != name:
            raise AssertionError(f"bad inspect line: {line!r}")
        close([float(v) for v in parts[1:]], expected, f"inspect {name}")


def verify_predict(binary, path, input_file, xs, w, b):
    result = call(binary, "predict", path, input_file)
    if result.returncode != 0:
        raise AssertionError(f"predict failed: {result.stderr!r}")
    lines = result.stdout.splitlines()
    if len(lines) != len(xs):
        raise AssertionError(f"predict output row count: {lines!r}")
    for line, expected in zip(lines, predict(xs, w, b)):
        fields = line.split(",")
        if len(fields) != len(b) or any(not x.strip() for x in fields):
            raise AssertionError(f"not numeric-only CSV: {line!r}")
        close([float(v) for v in fields], expected, "prediction")


def failure(binary, arguments, codes, absent=None):
    result = call(binary, *arguments)
    if result.returncode not in codes:
        raise AssertionError(
            f"{arguments!r}: expected exit {codes}, got {result.returncode}, stdout={result.stdout!r}, stderr={result.stderr!r}"
        )
    if result.stdout.strip():
        raise AssertionError(f"{arguments!r}: failure printed stdout {result.stdout!r}")
    if absent is not None and absent.exists():
        raise AssertionError(f"{arguments!r}: failed command created {absent}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()
    help_output = call(binary, "--help")
    if help_output.returncode != 0 or "boros fit" not in help_output.stdout:
        raise AssertionError("missing CLI usage")
    if not binary.is_file():
        parser.error("binary does not exist")
    with tempfile.TemporaryDirectory(prefix="boros-csv-cli-") as td:
        tmp = Path(td)
        training = tmp / "linear.csv"
        training.write_bytes(b" 1 , 3 \r\n -1, -1\r\n")
        inputs = tmp / "x.csv"
        inputs.write_text("1\n-1\n")
        model = tmp / "model.bin"
        resumed = tmp / "resumed.bin"
        xs, ys = [[1.0], [-1.0]], [[3.0], [-1.0]]
        w, b, before, after = train(xs, ys, [0.0], [0.0], 4, 0.125)
        verify_fit_output(call(binary, "fit", training, 1, 4, 0.125, model), before, after, "fit")
        original = decode_checkpoint(model, 1, 1, w, b)
        copy = tmp / "copy.bin"
        verify_fit_output(call(binary, "resume", model, training, 0, 0.125, copy), after, after, "zero")
        if copy.read_bytes() != original:
            raise AssertionError("zero-step resume changed the checkpoint")
        verify_inspect(binary, model, 1, 1, w, b)
        verify_predict(binary, model, inputs, xs, w, b)
        w2, b2, before2, after2 = train(xs, ys, w, b, 3, 0.125)
        verify_fit_output(
            call(binary, "resume", model, training, 3, 0.125, resumed), before2, after2, "resume"
        )
        decode_checkpoint(resumed, 1, 1, w2, b2)
        if model.read_bytes() != original:
            raise AssertionError("resume modified input checkpoint")
        verify_predict(binary, resumed, inputs, xs, w2, b2)

        multi = tmp / "multi.csv"
        multi.write_text("1,2,3,-1\n-1,0,0.5,2\n2,-1,-2,0.25\n")
        multi_x = tmp / "multi-x.csv"
        multi_x.write_text("1,2\n-1,0\n2,-1\n")
        x2 = [[1.0, 2.0], [-1.0, 0.0], [2.0, -1.0]]
        y2 = [[3.0, -1.0], [0.5, 2.0], [-2.0, 0.25]]
        multi_model = tmp / "multi.bin"
        mw, mb, mbefore, mafter = train(x2, y2, [0.0] * 4, [0.0] * 2, 5, 0.01)
        verify_fit_output(
            call(binary, "fit", multi, 2, 5, 0.01, multi_model), mbefore, mafter, "multi fit"
        )
        decode_checkpoint(multi_model, 2, 2, mw, mb)
        verify_inspect(binary, multi_model, 2, 2, mw, mb)
        verify_predict(binary, multi_model, multi_x, x2, mw, mb)

        for arguments in [
            (),
            ("fit",),
            ("resume",),
            ("inspect",),
            ("predict",),
            ("unknown",),
            ("inspect", model, "extra"),
        ]:
            failure(binary, arguments, {2})
        existing = tmp / "existing.bin"
        existing.write_bytes(b"preserve existing content")
        failure(binary, ("fit", training, 1, 4, 0.125, existing), {1})
        if existing.read_bytes() != b"preserve existing content":
            raise AssertionError("fit clobbered existing file")
        failure(binary, ("resume", model, training, 2, 0.1, existing), {1})
        if existing.read_bytes() != b"preserve existing content":
            raise AssertionError("resume clobbered existing file")
        for case, content in [
            ("ragged", "1,2\n3,4,5\n"),
            ("nonnumeric", "1,nope\n"),
            ("nonfinite", "NaN,1\n"),
            ("infinite", "1,inf\n"),
            ("trailing_comma", "1,2,\n"),
            ("blank_row", "1,2\n\n1,3\n"),
            ("training_bounds", "1e80,0\n"),
            ("empty", ""),
            ("too_wide", ",".join(["1"] * 66) + "\n"),
            ("too_many_rows", "1,2\n" * 65),
            ("oversized", "1," + "2" * (1024 * 1024) + "\n"),
        ]:
            bad = tmp / (case + ".csv")
            bad.write_text(content)
            output = tmp / (case + ".bin")
            failure(binary, ("fit", bad, 1, 1, 0.1, output), {1}, output)
        for case, output_count, steps, rate in [
            ("zero_outputs", 0, 1, 0.1),
            ("too_many_outputs", 65, 1, 0.1),
            ("bad_steps", 1, "not-a-number", 0.1),
            ("overflow_steps", 1, str(2**64), 0.1),
            ("huge_rate", 1, 1, 2.0**201),
            ("nan_rate", 1, 1, "NaN"),
            ("negative_rate", 1, 1, -0.1),
        ]:
            output = tmp / (case + ".bin")
            failure(binary, ("fit", training, output_count, steps, rate, output), {1, 2}, output)
        malformed = tmp / "malformed.bin"
        malformed.write_bytes(b"BOROSLN1\x01\x01\x00")
        failure(binary, ("inspect", malformed), {1})
        failure(binary, ("predict", malformed, inputs), {1})
        bad_prediction = tmp / "bad-predict.csv"
        bad_prediction.write_text("1,2\n")
        failure(binary, ("predict", model, bad_prediction), {1})
        missing = tmp / "missing.csv"
        missing_out = tmp / "missing.bin"
        failure(binary, ("fit", missing, 1, 1, 0.1, missing_out), {1}, missing_out)
    print(
        "CSV CLI fit, resume, inspect, predict, independent checkpoint and rejection checks passed"
    )


if __name__ == "__main__":
    main()
