#!/usr/bin/env python3
"""Compare actual x86 matrix and vector products to an independent binary64 left fold."""

import argparse
import random
import struct
import subprocess
import tempfile
from pathlib import Path

from toolchain import build


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def array(xs):
    # Use exact input bits, including the signs of zeros and subnormals.
    return "[" + ",".join(f"f64::from_bits({bits(v)})" for v in xs) + "]"


def reference(m, k, n, a, b):
    for row in range(m):
        for col in range(n):
            total = 0.0
            for t in range(k):
                total = total + a[row * k + t] * b[t * n + col]
            yield bits(total)


def cases():
    # Shape, association, double rounding, subnormal and endpoint witnesses.
    yield 0, 3, 2, [], [0.0] * 6
    yield 3, 2, 0, [0.0] * 6, []
    yield 2, 0, 3, [], []
    yield 1, 0, 1, [], []
    # (2^54 + -2^54) + 1 is 1. The right fold gives 0.
    yield 1, 3, 1, [2.0**54, -(2.0**54), 1.0], [1.0] * 3
    # The last product rounds to 1 before the addition. Fusing produces -2^-54.
    yield 1, 2, 1, [-1.0, 1.0 + 2.0**-27], [1.0, 1.0 - 2.0**-27]
    yield 1, 4, 1, [2.0**54, 1.0, -(2.0**54), 1.0], [1.0] * 4
    yield 1, 1, 1, [-0.0], [1.0]
    yield 1, 1, 1, [2.0**-1074], [1.0]
    yield 1, 3, 1, [0.1, -0.3, 0.7], [0.2, 0.4, -0.9]
    yield 1, 2, 1, [2.0**500, -(2.0**500)], [2.0**500, 2.0**500]
    yield 1, 64, 1, [2.0**500] * 64, [2.0**500] * 64
    # The same row crosses 16, 8, 4 and 2 column groups and the scalar tail.
    yield 1, 2, 31, [-1.0, 1.0 + 2.0**-27], [1.0] * 31 + [1.0 - 2.0**-27] * 31
    yield 1, 3, 31, [2.0**54, -(2.0**54), 1.0], [1.0] * 93
    yield 1, 1, 31, [1.0], [-0.0, 2.0**-1074, -(2.0**-1074)] * 10 + [2.0**-1074]
    yield 1, 64, 31, [2.0**500] * 64, [2.0**500] * (64 * 31)
    yield 5, 2, 13, [-1.0, 1.0 + 2.0**-27] * 5, [1.0] * 13 + [1.0 - 2.0**-27] * 13
    yield 4, 0, 8, [], []
    yield 4, 3, 8, [2.0**54, -(2.0**54), 1.0] * 4, [1.0] * 24
    # Odd heights cross the paired-row path and a final independent row.
    # Distinct rows detect a broadcast from the wrong row or an exchanged output.
    h = 2.0**54
    yield 3, 3, 4, [h, -h, 1.0, 1.0, h, -h, 4.0, 2.0, -1.0], [1.0, -1.0, 0.5, -0.0] * 3
    yield 3, 2, 8, [-1.0, 1.0 + 2.0**-27, 3.0, -0.5, -0.0, 2.0**-1074], (
        [1.0] * 8 + [1.0 - 2.0**-27] * 8
    )
    yield 5, 0, 4, [], []
    # Compacted left rows meet the 16-lane kernel, including negative zero,
    # a product that rounds to negative zero and an exact subnormal difference.
    tiny = 2.0**-1074
    patterns = [
        [-0.0, 0.0] * 8,
        [h, 0.0, -h, -0.0, 1.0] + [0.0]*11,
        [-tiny, 0.0, tiny] + [0.0]*13,
        [1.0, 0.0]*8,                     # exactly half occupied
        [0.0, 1.0]*7 + [-1.0, 1.0],      # dense fallback after the scan
        [1.0]*12 + [0.0]*4,              # early dense fallback
    ]
    right = [[1.0, 0.5, -0.0, -1.0, 2.0, -0.5, 0.0, -tiny]*8 for _ in range(16)]
    right[2][0] = 2.0
    right[2][1] = 1.0
    yield len(patterns), 16, 64, sum(patterns, []), sum(right, [])
    rng = random.Random(919)
    for m, k, n in [
        (2, 3, 4),
        (5, 1, 3),
        (3, 7, 5),
        (4, 3, 7),
        (4, 5, 8),
        (7, 9, 15),
        (9, 13, 16),
        (13, 17, 11),
        (64, 1, 9),
        (5, 4, 64),
        (64, 64, 64),
    ]:
        a = [rng.uniform(-4, 4) for _ in range(m * k)]
        b = [rng.uniform(-4, 4) for _ in range(k * n)]
        yield m, k, n, a, b


def generate():
    code = ["#![dialect(Rust)]", "use nn::Tensor;", "fn main() {"]
    expected = []
    for index, (m, k, n, a, b) in enumerate(cases()):
        code += [f"let a: [f64; {len(a)}] = {array(a)};", f"let b: [f64; {len(b)}] = {array(b)};"]
        outputs = list(reference(m, k, n, a, b))
        for func in (
            "kernel::matmul",
            "kernel::matmul_wide",
            "linalg::checked_matmul",
            "linalg::checked_matmul_lanes",
        ):
            call = f"{func}(&a, &b, {m}, {k}, {n})"
            if "checked" in func:
                call += ".unwrap()"
            code += [
                f"let out = {call};",
                f"assert!(out.len() == {m * n});",
                'for v in out { println!("{}", v.to_bits()); }',
            ]
            expected.extend((index, func, i, x) for i, x in enumerate(outputs))
        code += [
            f"let x = Tensor::try_cpu(&a, {m}, {k}).unwrap();",
            f"let y = Tensor::try_cpu(&b, {k}, {n}).unwrap();",
        ]
        outside_domain = any((v & ((1 << 63) - 1)) > bits(2.0**500) for v in outputs)
        for func in ("try_matmul", "try_matmul_wide"):
            if outside_domain:
                code.append(f"assert!(x.{func}(&y).is_err());")
                continue
            code += [
                f"let z = x.{func}(&y).unwrap();",
                f"assert!(z.rows() == {m} && z.cols() == {n});",
                'for v in z.values() { println!("{}", v.to_bits()); }',
            ]
            expected.extend((index, func, i, x) for i, x in enumerate(outputs))
        if m == n == 1:
            for func in ("kernel::dot", "kernel::dot_wide", "linalg::checked_dot"):
                call = f"{func}(&a, &b)"
                if "checked" in func:
                    call += ".unwrap()"
                code.append(f'println!("{{}}", {call}.to_bits());')
                expected.append((index, func, 0, outputs[0]))
            code.append('println!("{}", x.try_dot(&y).unwrap().to_bits());')
            expected.append((index, "Tensor::try_dot", 0, outputs[0]))
    code.append("}")
    return "\n".join(code), expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rattle_repo", type=Path)
    args = parser.parse_args()
    source, expected = generate()
    with tempfile.TemporaryDirectory(prefix="boros-matmul-") as temp:
        src = Path(temp) / "main.rt"
        src.write_text(source)
        for mode in ("baseline", "optimized"):
            binary = Path(temp) / mode
            build(args.rattle_repo, binary, "matmul_test", src, mode=mode)
            actual = subprocess.check_output([str(binary)], text=True, timeout=60).splitlines()
            if len(actual) != len(expected):
                raise AssertionError(
                    f"{mode} returned {len(actual)} values, expected {len(expected)}"
                )
            for (index, func, offset, want), got in zip(expected, actual):
                if int(got) != want:
                    raise AssertionError(
                        f"{mode} case {index} {func} output {offset} got {int(got):016x}, "
                        f"expected {want:016x}"
                    )
            print(
                f"{mode} matched {len(actual)} output bit patterns across {sum(1 for _ in cases())} cases"
            )


if __name__ == "__main__":
    main()
