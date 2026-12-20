#!/usr/bin/env python3
"""Check compiled unproved linear-step gradients using independent finite differences."""

import argparse
import math
import random
import subprocess
import tempfile
from pathlib import Path

from toolchain import build


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rattle_repo", type=Path)
    args = p.parse_args()
    rng = random.Random(349)
    cases = []
    code = ["#![dialect(Rust)]", "use kernel::linear_step;", "fn main() {"]
    for m, k, n in [(1, 1, 1), (3, 2, 2), (2, 3, 1)]:
        x = [rng.uniform(-1, 1) for _ in range(m * k)]
        w = [rng.uniform(-1, 1) for _ in range(k * n)]
        b = [rng.uniform(-1, 1) for _ in range(n)]
        y = [rng.uniform(-1, 1) for _ in range(m * n)]
        cases.append((m, k, n, x, w, b, y))

        def arr(xs):
            return "[" + ",".join(repr(v) for v in xs) + "]"

        code.append(
            f"let (w,b) = linear_step(&{arr(x)}, &{arr(w)}, &{arr(b)}, &{arr(y)}, {m}, {k}, {n}, 0.01);"
        )
        code.append('for v in w { println!("{}", v); } for v in b { println!("{}", v); }')
    code.append("}")
    with tempfile.TemporaryDirectory(prefix="boros-linear-grad-") as d:
        d = Path(d)
        src = d / "main.rt"
        src.write_text("\n".join(code))
        binary = d / "test"
        build(args.rattle_repo, binary, "gradtest", src)
        values = iter(map(float, subprocess.check_output([str(binary)], text=True).splitlines()))
        for m, k, n, x, w, b, y in cases:
            params = w + b

            def loss(p):
                return sum(
                    (
                        sum(x[i * k + t] * p[t * n + j] for t in range(k))
                        + p[k * n + j]
                        - y[i * n + j]
                    )
                    ** 2
                    for i in range(m)
                    for j in range(n)
                )

            for index, old in enumerate(params):
                new = next(values)
                h = 1e-5
                plus = params.copy()
                minus = params.copy()
                plus[index] += h
                minus[index] -= h
                finite_difference = (loss(plus) - loss(minus)) / (2 * h)
                actual = (old - new) / 0.01
                if not math.isclose(actual, finite_difference, rel_tol=1e-6, abs_tol=1e-7):
                    raise AssertionError((m, k, n, index, actual, finite_difference))
        try:
            next(values)
            raise AssertionError("unexpected extra output")
        except StopIteration:
            pass
    print("compiled unproved linear gradients agree with finite differences for 3 shapes")


if __name__ == "__main__":
    main()
