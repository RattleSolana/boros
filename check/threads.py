#!/usr/bin/env python3
"""Test output-block concurrency on real x86 binaries against a serial reference."""

import argparse
import os
import random
import struct
import subprocess
import tempfile
from pathlib import Path

from toolchain import build

# Rows, input columns, left width, right width, steps. The independent reference
# treats both blocks as one ordinary row-major matrix, including widths over 64.
CASES = [
    (0, 4, 3, 7, 2),
    (5, 0, 4, 1, 3),
    (1, 2, 1, 1, 0),
    (3, 2, 4, 3, 1),
    (5, 3, 4, 8, 5),
    (4, 4, 8, 5, 7),
    (3, 2, 2, 31, 5),
    (17, 5, 16, 4, 3),
    (3, 18, 1, 7, 4),
    (2, 3, 31, 33, 2),
    (3, 3, 64, 1, 4),
    (4, 2, 32, 64, 6),
    (2, 1, 64, 64, 2),
]
RATE = 0.015625

PRELUDE = r"""
#![dialect(Rust)]
use boros::{Linear, Tensor};

fn emit(x: &Tensor) {
    print!("{} {}", x.rows(), x.cols());
    for v in x.values() { print!(" {}", v.to_bits()); }
    println!("");
}

fn main() {
    let x = Tensor::full(1, 1, 1.0).unwrap();
    let bad = Tensor::full(2, 1, 1.0).unwrap();
    let huge = Tensor::full(1, 1, 3.273390607896142e150).unwrap();
    let empty = Tensor::full(1, 0, 0.0).unwrap();
    let (a, b) = parallel::matmul(&x, &empty, &x).unwrap();
    assert!(a.rows() == 1 && a.cols() == 0 && a.values().is_empty());
    assert!(b.rows() == 1 && b.cols() == 1 && b.values()[0] == 1.0);
    assert!(parallel::matmul(&x, &x, &bad).is_none());
    assert!(parallel::matmul(&x, &bad, &x).is_none());
    assert!(parallel::matmul(&huge, &x, &huge).is_none());
    assert!(parallel::matmul(&huge, &huge, &x).is_none());

    let big_weight = Tensor::full(1, 1, 8.034690221294951e59).unwrap();
    let a = Linear::zeros(1, 1).unwrap();
    let b = Linear::zeros(1, 1).unwrap();
    let before = a.to_bytes();
    let wrong_width = Linear::zeros(2, 1).unwrap();
    let large = Linear::new(big_weight, Tensor::full(1, 1, 0.0).unwrap()).unwrap();
    assert!(parallel::forward(&x, &a, &wrong_width).is_none());
    assert!(parallel::forward(&huge, &large, &a).is_none());
    assert!(parallel::forward(&huge, &a, &large).is_none());
    let h = Tensor::full(1, 1, 8.034690221294951e59).unwrap();
    assert!(parallel::fit(&x, &a, &x, &b, &h, 1.0, 1).is_some());
    // Only one block exceeds the parameter limit on update 2.
    assert!(parallel::fit(&x, &a, &x, &b, &h, 1.0, 2).is_none());
    assert!(parallel::fit(&x, &a, &h, &b, &x, 1.0, 2).is_none());
    assert!(parallel::fit(&x, &a, &bad, &b, &x, 0.125, 0).is_none());
    assert!(parallel::fit(&x, &a, &x, &b, &bad, 0.125, 0).is_none());
    assert!(parallel::fit(&x, &a, &x, &b, &x, f64::NAN, 1).is_none());
    assert!(parallel::fit(&x, &a, &x, &b, &x, -0.5, 0).is_none());
    assert!(parallel::fit(&x, &wrong_width, &x, &b, &x, 0.1, 1).is_none());
    assert!(a.to_bytes() == before && b.to_bytes() == before);

    // Reordering an inner dot to start with the final two terms would give zero.
    let order = Tensor::cpu(&[18014398509481984.0, -18014398509481984.0, 1.0], 1, 3).unwrap();
    let u = Tensor::full(3, 1, 1.0).unwrap();
    let v = Tensor::full(3, 4, -1.0).unwrap();
    let (p, q) = parallel::matmul(&order, &u, &v).unwrap();
    assert!(p.values()[0] == 1.0 && q.values()[3] == -1.0);
"""

# Each worker owns whole target columns. Compare its parameters byte for byte
# with an ordinary serial API call on the same block, then emit both for Python.
RUN = """
    let (p, q) = parallel::matmul(&x, &wl, &wr).unwrap();
    emit(&p);
    emit(&q);
    let left = Linear::new(wl, bl).unwrap();
    let right = Linear::new(wr, br).unwrap();
    let (a, b) = parallel::fit(&x, &left, &yl, &right, &yr, RATE, STEPS).unwrap();
    assert!(a.to_bytes() == left.fit(&x, &yl, RATE, STEPS).unwrap().to_bytes());
    assert!(b.to_bytes() == right.fit(&x, &yr, RATE, STEPS).unwrap().to_bytes());
    emit(a.weight());
    emit(b.weight());
    emit(a.bias());
    emit(b.bias());
    let (u, v) = parallel::forward(&x, &a, &b).unwrap();
    emit(&u);
    emit(&v);
"""


def bits(value):
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def product(x, w, m, k, n):
    out = [0.0] * (m * n)
    for r in range(m):
        for t in range(k):
            for j in range(n):
                out[r * n + j] += x[r * k + t] * w[t * n + j]
    return out


def fit(x, w, b, y, m, k, n, steps):
    for _ in range(steps):
        raw = product(x, w, m, k, n)
        dw = [0.0] * (k * n)
        db = [0.0] * n
        for r in range(m):
            for j in range(n):
                err = (raw[r * n + j] + b[j]) - y[r * n + j]
                db[j] += err
                for t in range(k):
                    dw[t * n + j] += x[r * k + t] * err
        w = [p - RATE * (g + g) for p, g in zip(w, dw, strict=True)]
        b = [p - RATE * (g + g) for p, g in zip(b, db, strict=True)]
    return w, b


def columns(values, stride, first, width):
    return [
        values[i + j] for i in range(0, len(values), stride) for j in range(first, first + width)
    ]


def tensor(name, rows, cols, values):
    literal = ", ".join(f"f64::from_bits({bits(value)})" for value in values)
    return f"    let {name} = Tensor::cpu(&[{literal}], {rows}, {cols}).unwrap();"


def generate():
    rng = random.Random(1049)
    source = [PRELUDE]
    expected = []

    def draw(count):
        return [rng.uniform(-0.75, 0.75) for _ in range(count)]

    for m, k, left, right, steps in CASES:
        n = left + right
        x, w, b, y = draw(m * k), draw(k * n), draw(n), draw(m * n)
        if not steps:
            w[0] = b[-1] = -0.0
        blocks = [("l", 0, left), ("r", left, right)]
        source.append("    {")
        source.append(tensor("x", m, k, x))
        for suffix, start, width in blocks:
            for name, count, values in [("w", k, w), ("b", 1, b), ("y", m, y)]:
                source.append(tensor(name + suffix, count, width, columns(values, n, start, width)))
        source.append(RUN.replace("RATE", str(RATE)).replace("STEPS", str(steps)))
        source.append("    }")
        trained, bias = fit(x, w, b, y, m, k, n, steps)
        prediction = [p + bias[j % n] for j, p in enumerate(product(x, trained, m, k, n))]
        for count, values in [(m, product(x, w, m, k, n)), (k, trained), (1, bias), (m, prediction)]:
            for _, start, width in blocks:
                expected.append([count, width, *map(bits, columns(values, n, start, width))])
    source.append("}")
    return "\n".join(source), expected


def run(binary, expected):
    lines = subprocess.check_output([binary], text=True, timeout=45).splitlines()
    for i, (line, want) in enumerate(zip(lines, expected, strict=True)):
        if list(map(int, line.split())) != want:
            raise AssertionError(f"{binary.name} case {i // 8}, block {i % 8}: binary64 mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rattle_repo", type=Path)
    args = parser.parse_args()
    source, expected = generate()
    cores = os.sched_getaffinity(0)
    sets = [{min(cores)}] if len(cores) == 1 else [{min(cores)}, cores]
    with tempfile.TemporaryDirectory(prefix="boros-threads-") as directory:
        src = Path(directory) / "main.rt"
        src.write_text(source)
        for mode in ("baseline", "optimized"):
            binary = Path(directory) / mode
            build(args.rattle_repo, binary, "threads_test", src, mode=mode, typed=True)
            try:
                for selection in sets:
                    os.sched_setaffinity(0, selection)
                    run(binary, expected)
            finally:
                os.sched_setaffinity(0, cores)
            numbers = sum(len(row) - 2 for row in expected)
            counts = [len(s) for s in sets]
            print(f"{mode}: {len(CASES)} cases, {numbers} values per run, CPU counts {counts}")


if __name__ == "__main__":
    main()
