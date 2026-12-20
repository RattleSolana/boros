#!/usr/bin/env python3
"""Compare compiled, unproved autodiff gradients with independent references."""

import argparse
import math
import subprocess
import tempfile
from pathlib import Path

from toolchain import build

SOURCE = r"""
#![dialect(Rust)]
use nn::{Tape, Tensor};
fn emit(name: &str, values: &[f64]) {
    print!("{}", name);
    for value in values { print!(" {}", value); }
    println!("");
}
fn main() {
    let mut tape = Tape::new();
    let x = tape.variable(&Tensor::cpu(&[-1.5, 0.25, 2.0], 1, 3)).unwrap();
    let square = tape.mul(&x, &x).unwrap();
    let mixed = tape.add(&square, &x).unwrap();
    let loss = tape.sum(&mixed).unwrap();
    let grads = tape.backward(&loss).unwrap();
    emit("shared", grads.get(&x).unwrap().unwrap().values());
    let again = tape.backward(&loss).unwrap();
    emit("repeated", again.get(&x).unwrap().unwrap().values());
    let inputs = tape.backward_inputs(&loss).unwrap();
    assert!(inputs.require(&x).unwrap().values() == grads.require(&x).unwrap().values());
    assert!(inputs.get(&square).unwrap().is_none());
    assert!(inputs.get(&loss).unwrap().is_none());
    assert!(grads.get(&square).unwrap().is_some());
    let late = tape.variable(&Tensor::cpu(&[3.0], 1, 1)).unwrap();
    assert!(grads.get(&late).is_err());
    let disconnected = tape.backward(&loss).unwrap();
    assert!(disconnected.get(&late).unwrap().is_none());
    assert!(disconnected.require(&late).is_err());
    let constant = tape.constant(&Tensor::cpu(&[3.0], 1, 1)).unwrap();
    let twice = tape.add(&constant, &constant).unwrap();
    assert!(tape.backward(&twice).is_err());
    let mixed_scalar = tape.mul(&twice, &late).unwrap();
    let tracked = tape.backward(&mixed_scalar).unwrap();
    assert!(tracked.require(&late).unwrap().values()[0] == 6.0);
    assert!(tracked.get(&constant).unwrap().is_none());
    assert!(tracked.get(&twice).unwrap().is_none());
    let limit = tape.variable(&Tensor::cpu(&[3.273390607896142e150], 1, 1)).unwrap();
    let bad_gradient = tape.mul(&limit, &limit);
    assert!(bad_gradient.is_err());
    let zero = tape.variable(&Tensor::cpu(&[0.0], 1, 1)).unwrap();
    let a = tape.mul(&zero, &limit).unwrap();
    let doubled = tape.add(&a, &a).unwrap();
    assert!(tape.backward(&doubled).is_err());
    assert!(tape.backward(&a).unwrap().require(&zero).unwrap().values()[0] == 3.273390607896142e150);
    let mut other = Tape::new();
    let foreign = other.variable(&Tensor::cpu(&[1.0], 1, 1)).unwrap();
    assert!(tape.value(&foreign).is_err());
    assert!(tape.add(&x, &foreign).is_err());
    assert!(disconnected.get(&foreign).is_err());
    assert!(tape.backward(&x).is_err());

    let a = tape.variable(&Tensor::cpu(&[0.2, -0.4, 0.7, 1.1, 0.3, -0.8], 2, 3)).unwrap();
    let b = tape.variable(&Tensor::cpu(&[0.5, -0.2, 0.9, 0.4, -0.6, 0.8], 3, 2)).unwrap();
    let bias = tape.variable(&Tensor::cpu(&[0.1, -0.3], 1, 2)).unwrap();
    let target = tape.variable(&Tensor::cpu(&[0.0, 0.2, -0.1, 0.4], 2, 2)).unwrap();
    let product = tape.linear(&a, &b, &bias).unwrap();
    let transposed = tape.transpose(&product).unwrap();
    let twice = tape.transpose(&transposed).unwrap();
    let err = tape.squared_error(&twice, &target).unwrap();
    let g = tape.backward(&err).unwrap();
    emit("a", g.get(&a).unwrap().unwrap().values());
    emit("b", g.get(&b).unwrap().unwrap().values());
    emit("bias", g.get(&bias).unwrap().unwrap().values());
    let direct = tape.matmul(&a, &b).unwrap();
    let expanded = tape.broadcast_rows(&bias, 2).unwrap();
    let separate = tape.add(&direct, &expanded).unwrap();
    let delta = tape.sub(&product, &separate).unwrap();
    emit("linear_delta", tape.value(&delta).unwrap().values());
    assert!(tape.matmul(&a, &a).is_err());
    assert!(tape.add(&a, &bias).is_err());
    assert!(tape.broadcast_rows(&a, 2).is_err());
    let large_rows = tape.broadcast_rows(&bias, 65);
    assert!(large_rows.is_err());

    let r = tape.variable(&Tensor::cpu(&[-1.0, 0.0, 2.0], 1, 3)).unwrap();
    let r_out = tape.relu(&r).unwrap();
    let r_sum = tape.sum(&r_out).unwrap();
    let r_grad = tape.backward(&r_sum).unwrap();
    emit("relu", r_grad.get(&r).unwrap().unwrap().values());
    let mean = tape.mean(&r).unwrap();
    let mean_grad = tape.backward(&mean).unwrap();
    emit("mean", mean_grad.get(&r).unwrap().unwrap().values());
    let empty = tape.variable(&Tensor::cpu(&[], 0, 3)).unwrap();
    assert!(tape.mean(&empty).is_err());
    let empty_sum = tape.sum(&empty).unwrap();
    assert!(tape.value(&empty_sum).unwrap().values()[0] == 0.0);
    let empty_grad = tape.backward(&empty_sum).unwrap();
    assert!(empty_grad.get(&empty).unwrap().unwrap().values().len() == 0);

    let unit = tape.variable(&Tensor::try_full(1, 1, 1.0).unwrap()).unwrap();
    let huge = tape.variable(&Tensor::try_full(1, 2, 1.8092513943330656e75).unwrap()).unwrap();
    let zeros = tape.constant(&Tensor::try_full(1, 2, 0.0).unwrap()).unwrap();
    let count = tape.node_count();
    for _ in 0..100 {
        assert!(tape.linear(&unit, &limit, &limit).is_err());
        assert!(tape.squared_error(&huge, &zeros).is_err());
        assert!(tape.node_count() == count);
    }
    assert!(tape.backward_inputs(&unit).unwrap().require(&unit).unwrap().values()[0] == 1.0);
    tape.clear();
    assert!(tape.node_count() == 0);
    let fresh = tape.variable(&Tensor::try_full(1, 1, 1.0).unwrap()).unwrap();
    assert!(tape.value(&x).is_err());
    assert!(tape.backward(&x).is_err());
    assert!(grads.get(&fresh).is_err());
    assert!(grads.require(&x).unwrap().values()[0] == -2.0);
}
"""

A = [0.2, -0.4, 0.7, 1.1, 0.3, -0.8]
B = [0.5, -0.2, 0.9, 0.4, -0.6, 0.8]
BIAS = [0.1, -0.3]
TARGET = [0.0, 0.2, -0.1, 0.4]


def objective(a, b, bias):
    # Sum of squared residuals, row-major 2x3 times 3x2.
    return sum(
        (sum(a[3 * i + k] * b[2 * k + j] for k in range(3)) + bias[j] - TARGET[2 * i + j]) ** 2
        for i in range(2)
        for j in range(2)
    )


def finite_difference(a, b, bias, which):
    arrays = [a[:], b[:], bias[:]]
    result = []
    for i in range(len(arrays[which])):
        old = arrays[which][i]
        h = 1e-6
        arrays[which][i] = old + h
        plus = objective(*arrays)
        arrays[which][i] = old - h
        minus = objective(*arrays)
        arrays[which][i] = old
        result.append((plus - minus) / (2 * h))
    return result


def close(actual, expected, tolerance=1e-8):
    assert len(actual) == len(expected), (actual, expected)
    for x, y in zip(actual, expected):
        assert math.isclose(x, y, rel_tol=tolerance, abs_tol=tolerance), (x, y)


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
    with tempfile.TemporaryDirectory(prefix="boros-autodiff-") as tmp:
        tmp = Path(tmp)
        source, binary = tmp / "main.rt", tmp / "autodiff-check"
        source.write_text(SOURCE)
        build(args.rattle_repo, binary, "autodiff_check", source)
        output = subprocess.run([str(binary)], check=True, capture_output=True, text=True).stdout
    results = {}
    for line in output.splitlines():
        name, *numbers = line.split()
        assert name not in results, name
        results[name] = [float(x) for x in numbers]
    assert set(results) == {"shared", "repeated", "a", "b", "bias", "linear_delta", "relu", "mean"}
    expected_shared = [2 * x + 1 for x in [-1.5, 0.25, 2.0]]
    close(results["shared"], expected_shared)
    close(results["repeated"], expected_shared)
    for i, name in enumerate(("a", "b", "bias")):
        close(results[name], finite_difference(A, B, BIAS, i))
    close(results["linear_delta"], [0.0] * 4, 1e-12)
    close(results["relu"], [0.0, 0.0, 1.0])
    close(results["mean"], [1 / 3] * 3)
    if torch is not None:
        a = torch.tensor(A, dtype=torch.float64, requires_grad=True)
        b = torch.tensor(B, dtype=torch.float64, requires_grad=True)
        bias = torch.tensor(BIAS, dtype=torch.float64, requires_grad=True)
        y = torch.tensor(TARGET, dtype=torch.float64).reshape(2, 2)
        ((a.reshape(2, 3) @ b.reshape(3, 2) + bias - y) ** 2).sum().backward()
        for name, grad in [("a", a.grad), ("b", b.grad), ("bias", bias.grad)]:
            close(results[name], grad.tolist(), 1e-12)
    print(
        "autodiff finite differences, graph invariants and shape errors passed"
        + ("; PyTorch agrees" if torch is not None else "; PyTorch unavailable")
    )


if __name__ == "__main__":
    main()
