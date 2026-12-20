#!/usr/bin/env python3
"""Differential tests of compiled, unproved fit, step and tensor layout operations."""

import argparse
import math
import random
import struct
import subprocess
import tempfile
from pathlib import Path

from toolchain import build


def bits(value):
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def reference(m, k, n, x, w, b, y, rate, steps):
    w, b = list(w), list(b)
    for _ in range(steps):
        residual = []
        for row in range(m):
            for col in range(n):
                value = 0.0
                for t in range(k):
                    value += x[row * k + t] * w[t * n + col]
                residual.append((value + b[col]) - y[row * n + col])
        dw = []
        for t in range(k):
            for col in range(n):
                acc = 0.0
                for row in range(m):
                    acc += x[row * k + t] * residual[row * n + col]
                dw.append(acc + acc)
        db = []
        for col in range(n):
            acc = 0.0
            for row in range(m):
                acc += 1.0 * residual[row * n + col]
            db.append(acc + acc)
        w = [v - rate * g for v, g in zip(w, dw)]
        b = [v - rate * g for v, g in zip(b, db)]
    return w + b


def cases():
    rng = random.Random(2003)
    result = []
    for m, k, n in [(3, 2, 3), (2, 3, 1), (4, 0, 2), (0, 2, 2)]:

        def values(count):
            return [rng.randint(-12, 12) / 8.0 for _ in range(count)]

        x, w, b, y = values(m * k), values(k * n), values(n), values(m * n)
        for steps in (0, 1, 25):
            result.append((m, k, n, x, w, b, y, 0.01, steps))
    # Exercise complete 4/8/16-column groups, tails, multiple groups and
    # the largest supported output width. Batch dimensions also cross SIMD
    # group boundaries in the transposed gradient product.
    for m, k, n in [
        (5, 7, 4),
        (9, 3, 5),
        (17, 5, 8),
        (3, 9, 9),
        (5, 3, 16),
        (7, 5, 17),
        (9, 2, 31),
        (3, 5, 32),
        (5, 7, 33),
        (4, 3, 63),
        (3, 4, 64),
    ]:

        def values(count):
            return [rng.randint(-12, 12) / 8.0 for _ in range(count)]

        x, w, b, y = values(m * k), values(k * n), values(n), values(m * n)
        for steps in (1, 4):
            result.append((m, k, n, x, w, b, y, 0.01, steps))
    # In each output, the left fold of [2^53, 1, -2^53, 1] is 1;
    # alternative associations can produce 0 or 2.  The bias update makes
    # that forward discrepancy visible in the final parameters.
    n = 17
    result.append(
        (
            1,
            4,
            n,
            [1.0] * 4,
            [v for v in (2.0**53, 1.0, -(2.0**53), 1.0) for _ in range(n)],
            [0.0] * n,
            [0.0] * n,
            0.25,
            1,
        )
    )
    return result


def source_for(all_cases):
    def array(values):
        return "[" + ",".join(repr(v) for v in values) + "]"

    lines = [
        """#![dialect(Rust)]
use nn::{Linear, Tensor, ModelError};
fn emit(case: usize, path: usize, w: &[f64], b: &[f64]) {
    for v in w { println!("{} {} {}", case, path, v.to_bits()); }
    for v in b { println!("{} {} {}", case, path, v.to_bits()); }
}
fn main() {"""
    ]
    for idx, (m, k, n, x, w, b, y, rate, steps) in enumerate(all_cases):
        lines.append(f"""{{
let x = {array(x)}; let w = {array(w)}; let b = {array(b)}; let y = {array(y)};
let input = Tensor::try_cpu(&x, {m}, {k}).unwrap();
let target = Tensor::try_cpu(&y, {m}, {n}).unwrap();
let make = || Linear::try_new(Tensor::try_cpu(&w, {k}, {n}).unwrap(), Tensor::try_cpu(&b, 1, {n}).unwrap()).unwrap();
let fitted = make().try_fit(&input, &target, {rate}, {steps}).unwrap();
emit({idx}, 0, fitted.weight().values(), fitted.bias().values());
let mut repeated = make();
let mut legacy = make();
let mut direct_w = w.to_vec(); let mut direct_b = b.to_vec();
let mut kernel_w = w.to_vec(); let mut kernel_b = b.to_vec();
for _ in 0..{steps} {{
    repeated = repeated.try_step(&input, &target, {rate}).unwrap();
    legacy = legacy.step(&input, &target, {rate});
    (direct_w, direct_b) = linalg::step(&x, &direct_w, &direct_b, &y, {m}, {k}, {n}, {rate}).unwrap();
    (kernel_w, kernel_b) = kernel::linear_step(&x, &kernel_w, &kernel_b, &y, {m}, {k}, {n}, {rate});
}}
emit({idx}, 1, repeated.weight().values(), repeated.bias().values());
emit({idx}, 2, legacy.weight().values(), legacy.bias().values());
emit({idx}, 3, &direct_w, &direct_b);
emit({idx}, 4, &kernel_w, &kernel_b);
let (fw, fb) = linalg::fit(&x, w.to_vec(), b.to_vec(), &y, {m}, {k}, {n}, {rate}, {steps}).unwrap();
emit({idx}, 5, &fw, &fb);
}}""")
    lines.append("""
let a = Tensor::try_cpu(&[-0.0, 1.0, 2.0, 3.0, 4.0, 5.0], 2, 3).unwrap();
let t = a.try_transpose().unwrap();
assert!(t.rows() == 3 && t.cols() == 2);
let expected = [-0.0f64, 3.0, 1.0, 4.0, 2.0, 5.0];
for i in 0..6 { assert!(t.values()[i].to_bits() == expected[i].to_bits()); }
let row = Tensor::try_cpu(&[-0.0, 2.0], 1, 2).unwrap();
let tiled = row.try_broadcast_rows(3).unwrap();
assert!(tiled.rows() == 3 && tiled.cols() == 2);
for i in 0..6 { assert!(tiled.values()[i].to_bits() == row.values()[i % 2].to_bits()); }
let zero = Tensor::try_full(2, 3, -0.0).unwrap();
for v in zero.values() { assert!(v.to_bits() == (-0.0f64).to_bits()); }
assert!(Tensor::try_full(65, 1, 0.0).is_err());
assert!(Tensor::try_full(1, 1, f64::NAN).is_err());
assert!(a.try_broadcast_rows(1).is_err());
assert!(row.try_broadcast_rows(65).is_err());
let empty = Tensor::try_cpu(&[], 0, 3).unwrap().try_transpose().unwrap();
assert!(empty.rows() == 3 && empty.cols() == 0 && empty.values().is_empty());
let w = Tensor::try_cpu(&[0.0], 1, 1).unwrap();
let b = Tensor::try_cpu(&[0.0], 1, 1).unwrap();
let layer = Linear::try_new(w, b).unwrap();
let x = Tensor::try_cpu(&[1.0], 1, 1).unwrap();
let y = Tensor::try_cpu(&[-8.034690221294951e59], 1, 1).unwrap();
assert!(layer.try_fit(&x, &y, 1.0, 1).is_ok());
assert!(matches!(layer.try_fit(&x, &y, 1.0, 2), Err(ModelError::NumericalDomain)));
assert!(layer.weight().values()[0] == 0.0 && layer.bias().values()[0] == 0.0);
assert!(layer.try_fit(&x, &y, f64::NAN, 0).is_err());
println!("LAYOUT_OK");
}""")
    return "\n".join(lines)


def check_torch(all_cases, required):
    try:
        import torch
    except ImportError:
        if required:
            raise SystemExit("PyTorch requested by --require-torch but not installed")
        print("PyTorch unavailable; optional autograd comparison skipped")
        return
    torch.set_num_threads(1)
    skipped_order_sensitive = 0
    for m, k, n, x, w, b, y, rate, steps in all_cases:
        # BLAS is free to reassociate reductions; this deliberately
        # ill-conditioned case requires our exact left-fold semantics.
        if any(abs(value) >= 2.0**53 for value in w):
            skipped_order_sensitive += 1
            continue
        xt = torch.tensor(x, dtype=torch.float64).reshape(m, k)
        yt = torch.tensor(y, dtype=torch.float64).reshape(m, n)
        wt = torch.tensor(w, dtype=torch.float64).reshape(k, n).requires_grad_()
        bt = torch.tensor(b, dtype=torch.float64).reshape(1, n).requires_grad_()
        for _ in range(steps):
            loss = ((xt @ wt + bt - yt) ** 2).sum()
            gw, gb = torch.autograd.grad(loss, (wt, bt))
            wt = (wt - rate * gw).detach().requires_grad_()
            bt = (bt - rate * gb).detach().requires_grad_()
        actual = wt.detach().reshape(-1).tolist() + bt.detach().reshape(-1).tolist()
        expected = reference(m, k, n, x, w, b, y, rate, steps)
        if any(
            not math.isclose(a, e, rel_tol=1e-10, abs_tol=1e-12) for a, e in zip(actual, expected)
        ):
            raise AssertionError(f"PyTorch mismatch {m, k, n, steps}: {actual} vs {expected}")
    print(
        f"PyTorch {torch.__version__}: well-conditioned cases match autograd within tolerance; "
        f"{skipped_order_sensitive} exact-order case(s) omitted"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rattle_repo", type=Path)
    parser.add_argument("--require-torch", action="store_true")
    args = parser.parse_args()
    all_cases = cases()
    with tempfile.TemporaryDirectory(prefix="boros-fit-test-") as d:
        source = Path(d) / "main.rt"
        binary = Path(d) / "test"
        source.write_text(source_for(all_cases))
        build(args.rattle_repo, binary, "fit_test", source)
        lines = subprocess.check_output([str(binary)], text=True).splitlines()
    if not lines or lines[-1] != "LAYOUT_OK":
        raise AssertionError("layout and rejection checks did not complete")
    observed = {}
    for line in lines[:-1]:
        case, path, value = map(int, line.split())
        observed.setdefault((case, path), []).append(value)
    for idx, c in enumerate(all_cases):
        expected = [bits(v) for v in reference(*c)]
        for path in range(6):
            actual = observed.pop((idx, path), [])
            if actual != expected:
                raise AssertionError(f"case {idx}, path {path}: {actual} != {expected}")
    if observed:
        raise AssertionError(f"unexpected output records: {observed}")
    print(
        f"{len(all_cases)} fit cases: six implementations match ordered Python reference bitwise; layout and rejection checks passed"
    )
    check_torch(all_cases, args.require_torch)


if __name__ == "__main__":
    main()
