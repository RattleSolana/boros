#!/usr/bin/env python3
"""Check compiled pullbacks against ordered binary64 and centered differences."""

import argparse
import math
import random
import struct
import subprocess
import tempfile
from pathlib import Path

from toolchain import build

RATE = 0.03125

PRELUDE = r"""
#![dialect(Rust)]
use backward::{linear, mlp_forward, mlp_step, relu, squared_error};
use boros::{Linear, Tensor};
fn emit(x: &Tensor) {
    print!("{} {}", x.rows(), x.cols());
    for v in x.values() { print!(" {}", v.to_bits()); }
    println!("");
}
fn main() {
    let zeros = Tensor::cpu(&[-0.0, 0.0, -3.0, 1.0], 2, 2).unwrap();
    let up = Tensor::cpu(&[-1.0, 2.0, -3.0, -0.0], 2, 2).unwrap();
    emit(&relu(&zeros, &up).unwrap());
    let huge = Tensor::full(1, 1, 3.273390607896142e150).unwrap();
    let row = Tensor::full(1, 4096, 1.0).unwrap();
    let col = row.transpose();
    assert!(row.dot(&col).unwrap() == 4096.0);
    assert!(row.matmul(&col).unwrap().values()[0] == 4096.0);
    assert!(Tensor::full(4097, 0, 0.0).is_none());
    assert!(Tensor::cpu(&[], 0, 4097).is_none());
    assert!(Tensor::from_vec(vec![1.0], 1, 2).is_none());
    assert!(Tensor::from_vec(vec![f64::NAN], 1, 1).is_none());
    let features = Tensor::from_vec(vec![0.25; 784 * 67], 67, 784).unwrap();
    let wide = Tensor::full(784, 128, 2.0).unwrap();
    let out = features.matmul(&wide).unwrap();
    assert!(out.rows() == 67 && out.cols() == 128 && out.sum() == 3361792.0);
    assert!(out.values()[8575] == 392.0);
    let bias = Tensor::full(1, 128, 0.0).unwrap();
    assert!(Linear::new(wide, bias).is_none());
    let unit = Tensor::full(1, 1, 1.0).unwrap();
    let a = Linear::zeros(1, 1).unwrap();
    let b = Linear::zeros(1, 2).unwrap();
    let wide = Tensor::full(1, 2, 1.0).unwrap();
    let g = linear(&a, &unit, &huge).unwrap();
    let h = linear(&b, &unit, &wide).unwrap();
    assert!(g.add(&g).is_none());
    assert!(g.add(&h).is_none());
    assert!(g.apply(&a, 1.0).is_none());
    assert!(g.apply(&b, 0.0).is_none());
    assert!(g.apply(&a, -1.0).is_none());
    assert!(relu(&unit, &wide).is_none());
    assert!(linear(&a, &unit, &wide).is_none());
    assert!(linear(&a, &wide, &unit).is_none());
    assert!(squared_error(&huge, &unit).is_none());
    assert!(mlp_step(&a, &a, &unit, &wide, 0.0).is_none());
    assert!(mlp_step(&a, &a, &unit, &unit, 3.273390607896142e150).is_none());
    assert!(a.bias().values()[0] == 0.0);
    // Cancellation distinguishes the strict left fold from pairwise reduction.
    let col = Tensor::cpu(&[18014398509481984.0, 1.0, -18014398509481984.0, 1.0], 4, 1).unwrap();
    let row = backward::broadcast_rows(&col).unwrap();
    assert!(row.values()[0] == 1.0);
    let square = Tensor::full(64, 64, 1.0).unwrap();
    let (l, r) = backward::matmul(&square, &square, &square).unwrap();
    assert!(l.values()[4095] == 64.0 && r.sum() == 262144.0);
    assert!(backward::matmul(&square, &unit, &unit).is_none());
"""

CASE = r"""
    let first = Linear::new(w, b).unwrap();
    let second = Linear::new(v, c).unwrap();
    let z = first.forward(&x).unwrap();
    let hidden = z.relu();
    let pred = second.forward(&hidden).unwrap();
    let network = mlp_forward(&first, &second, &x).unwrap();
    assert!(pred.values() == network.values());
    let dy = squared_error(&pred, &y).unwrap();
    let right = linear(&second, &hidden, &dy).unwrap();
    let dz = relu(&z, right.input()).unwrap();
    let left = linear(&first, &x, &dz).unwrap();
    emit(left.input());
    emit(left.weight());
    emit(left.bias());
    emit(right.weight());
    emit(right.bias());
    emit(right.input());
    emit(&dz);
    let shared = left.add(&left).unwrap();
    emit(shared.input());
    emit(shared.weight());
    emit(shared.bias());
    let (a, b) = mlp_step(&first, &second, &x, &y, 0.03125).unwrap();
    emit(a.weight());
    emit(a.bias());
    emit(b.weight());
    emit(b.bias());
    let saved_a = Linear::from_bytes(&a.to_bytes()).unwrap();
    let saved_b = Linear::from_bytes(&b.to_bytes()).unwrap();
    let (c, d) = mlp_step(&saved_a, &saved_b, &x, &y, 0.03125).unwrap();
    emit(c.weight());
    emit(c.bias());
    emit(d.weight());
    emit(d.bias());
"""


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def forward(m, k, n, x, w, b):
    result = []
    for i in range(m):
        for j in range(n):
            value = 0.0
            for t in range(k):
                value += x[i * k + t] * w[t * n + j]
            result.append(value + b[j])
    return result


def pullback(m, k, n, x, w, g):
    # Traverse each sample once, distributing derivatives to the three arguments.
    dx, dw, db = [0.0] * (m * k), [0.0] * (k * n), [0.0] * n
    for i in range(m):
        for j in range(n):
            value = g[i * n + j]
            db[j] += value
            for t in range(k):
                dx[i * k + t] += value * w[t * n + j]
                dw[t * n + j] += x[i * k + t] * value
    return dx, dw, db


def reference(m, k, h, n, x, w, b, v, c, y):
    z = forward(m, k, h, x, w, b)
    a = [max(0.0, value) for value in z]
    out = forward(m, h, n, a, v, c)
    dy = [2.0 * (p - t) for p, t in zip(out, y, strict=True)]
    da, dv, dc = pullback(m, h, n, a, v, dy)
    dz = [g if pre > 0 else 0.0 for g, pre in zip(da, z, strict=True)]
    dx, dw, db = pullback(m, k, h, x, w, dz)
    gradients = [dx, dw, db, dv, dc]
    shared = [[g + g for g in values] for values in [dx, dw, db]]
    updated = [
        [p - RATE * g for p, g in zip(params, grads, strict=True)]
        for params, grads in zip([w, b, v, c], gradients[1:], strict=True)
    ]
    return gradients + [da, dz] + shared + updated


def finite_difference(shape, arrays, gradients):
    m, k, h, n = shape
    x, w, b, v, c, y = arrays
    if min(map(abs, forward(m, k, h, x, w, b))) < 1e-4:
        raise AssertionError("finite difference too close to a ReLU kink")

    def loss():
        a = [max(0.0, value) for value in forward(m, k, h, x, w, b)]
        out = forward(m, h, n, a, v, c)
        return math.fsum((p - t) ** 2 for p, t in zip(out, y, strict=True))

    for values, grad in zip(arrays[:5], gradients[:5], strict=True):
        for i, old in enumerate(values):
            step = 1e-5
            values[i] = old + step
            plus = loss()
            values[i] = old - step
            minus = loss()
            values[i] = old
            expected = (plus - minus) / (2 * step)
            if not math.isclose(grad[i], expected, abs_tol=1e-7, rel_tol=1e-7):
                raise AssertionError((shape, i, grad[i], expected))


def torch_gradients(torch, dims, arrays, gradients):
    variables = [
        torch.tensor(values, dtype=torch.float64).reshape(shape).requires_grad_()
        for values, shape in zip(arrays[:5], dims[:5], strict=True)
    ]
    x, w, b, v, c = variables
    target = torch.tensor(arrays[-1], dtype=torch.float64).reshape(dims[-1])
    prediction = torch.relu(x @ w + b) @ v + c
    loss = ((prediction - target) ** 2).sum()
    refs = torch.autograd.grad(loss, variables)
    for ref, grad in zip(refs, gradients[:5], strict=True):
        for a, b in zip(ref.flatten().tolist(), grad, strict=True):
            if not math.isclose(a, b, abs_tol=1e-11, rel_tol=1e-11):
                raise AssertionError((dims, a, b))


def generate(torch=None):
    code = [PRELUDE]
    expected = [[2, 2, 0, 0, 0, bits(-0.0)]]
    rng = random.Random(759)
    for m, k, h, n in [(3, 2, 4, 3), (1, 3, 2, 1), (0, 4, 2, 3), (5, 0, 1, 2), (5, 7, 17, 9)]:
        dims = [(m, k), (k, h), (1, h), (h, n), (1, n), (m, n)]
        arrays = [[rng.uniform(-1, 1) for _ in range(r * s)] for r, s in dims]
        for name, (r, s), values in zip("xwbvcy", dims, arrays, strict=True):
            entries = ",".join(f"f64::from_bits({bits(a)})" for a in values)
            code.append(f"let {name} = Tensor::cpu(&[{entries}], {r}, {s}).unwrap();")
        code.append(CASE)
        results = reference(m, k, h, n, *arrays)
        if m:
            finite_difference((m, k, h, n), arrays, results)
        if torch is not None:
            torch_gradients(torch, dims, arrays, results)
        resumed = reference(m, k, h, n, arrays[0], *results[-4:], arrays[-1])
        results.extend(resumed[-4:])
        shapes = dims[:5] + [(m, h), (m, h)] + dims[:3] + dims[1:5] * 2
        for (r, s), values in zip(shapes, results, strict=True):
            expected.append([r, s, *map(bits, values)])
    code.append("}")
    return "\n".join(code), expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rattle_repo", type=Path)
    parser.add_argument("--require-torch", action="store_true")
    args = parser.parse_args()
    try:
        import torch
    except ImportError:
        if args.require_torch:
            raise SystemExit("PyTorch is required but not installed")
        torch = None
    if torch is not None:
        torch.set_num_threads(1)
    code, expected = generate(torch)
    with tempfile.TemporaryDirectory(prefix="boros-pullbacks-") as tmp:
        src = Path(tmp) / "main.rt"
        src.write_text(code)
        for mode in ("baseline", "optimized"):
            binary = Path(tmp) / mode
            build(args.rattle_repo, binary, "pullback_check", src, mode=mode, typed=True)
            output = subprocess.check_output([binary], text=True, timeout=30)
            actual = [list(map(int, line.split())) for line in output.splitlines()]
            for row, (a, b) in enumerate(zip(actual, expected, strict=True)):
                if a != b:
                    raise AssertionError((mode, row, a, b))
            print(f"{mode}: {len(expected)} pullback and update tensors match bitwise")
    print("Gradients agree with finite differences away from ReLU kinks")
    if torch is not None:
        print(f"PyTorch {torch.__version__}: CPU autograd agrees with both layer gradients and dX")


if __name__ == "__main__":
    main()
