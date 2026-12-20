#!/usr/bin/env python3
"""Differential tests of compiled, unproved MLP and LayerNorm models."""

import argparse
import math
import subprocess
import tempfile
from pathlib import Path

from toolchain import build

X = [1.0, -0.5, -0.25, 1.5]
Y = [0.5, -1.0, 1.25, 0.25]
W1 = [0.25, -0.5, 0.125, 0.5, 0.25, -0.375]
B1 = [2.0, -2.0, 1.5]
W2 = [0.5, -0.25, 0.125, 0.375, -0.5, 0.75]
B2 = [0.125, -0.25]
NX = [1.0, -0.5, 2.0, -1.0, 0.25, 0.75]
NY = [0.25, -1.0, 0.5, 1.0, -0.25, 0.75]
GAMMA = [1.25, -0.75, 0.5]
BETA = [0.125, -0.25, 0.375]
RATE = 0.001
EPS = 0.125


def mlp_forward(x, w1, b1, w2, b2):
    result, pre, hidden = [], [], []
    for row in range(2):
        p = [sum(x[row * 2 + t] * w1[t * 3 + j] for t in range(2)) + b1[j] for j in range(3)]
        pre.extend(p)
        h = [max(0.0, v) for v in p]
        hidden.extend(h)
        result.extend([sum(h[t] * w2[t * 2 + j] for t in range(3)) + b2[j] for j in range(2)])
    return result, pre, hidden


def mlp_step(w1, b1, w2, b2):
    pred, pre, hidden = mlp_forward(X, w1, b1, w2, b2)
    err = [a - b for a, b in zip(pred, Y)]
    gated = [
        sum(err[row * 2 + j] * w2[t * 2 + j] for j in range(2)) if pre[row * 3 + t] > 0 else 0.0
        for row in range(2)
        for t in range(3)
    ]
    dw1 = [
        2.0 * sum(gated[row * 3 + j] * X[row * 2 + t] for row in range(2))
        for t in range(2)
        for j in range(3)
    ]
    db1 = [2.0 * sum(gated[row * 3 + j] for row in range(2)) for j in range(3)]
    dw2 = [
        2.0 * sum(err[row * 2 + j] * hidden[row * 3 + t] for row in range(2))
        for t in range(3)
        for j in range(2)
    ]
    db2 = [2.0 * sum(err[row * 2 + j] for row in range(2)) for j in range(2)]
    return tuple(
        [v - RATE * g for v, g in zip(values, grad)]
        for values, grad in zip((w1, b1, w2, b2), (dw1, db1, dw2, db2))
    )


def norm_forward(x, gamma, beta, eps=EPS):
    result, hats = [], []
    for row in range(len(x) // len(gamma)):
        values = x[row * len(gamma) : (row + 1) * len(gamma)]
        mean = sum(values) / len(gamma)
        var = sum((v - mean) * (v - mean) for v in values) / len(gamma)
        inv = 1.0 / math.sqrt(var + eps)
        h = [(v - mean) * inv for v in values]
        hats.extend(h)
        result.extend([v * g + b for v, g, b in zip(h, gamma, beta)])
    return result, hats


def norm_step(gamma, beta):
    pred, hats = norm_forward(NX, gamma, beta)
    up = [(p - y) * 2.0 for p, y in zip(pred, NY)]
    dg = [sum(up[r * 3 + c] * hats[r * 3 + c] for r in range(2)) for c in range(3)]
    db = [sum(up[r * 3 + c] for r in range(2)) for c in range(3)]
    return ([v - RATE * g for v, g in zip(gamma, dg)], [v - RATE * g for v, g in zip(beta, db)])


def close(label, actual, expected, tol=1e-10):
    if len(actual) != len(expected) or any(
        not math.isfinite(a) or not math.isclose(a, b, rel_tol=tol, abs_tol=1e-11)
        for a, b in zip(actual, expected)
    ):
        raise AssertionError(f"{label}: {actual!r} != {expected!r}")


def finite_difference():
    params = W1 + B1 + W2 + B2

    def split(p):
        return p[:6], p[6:9], p[9:15], p[15:]

    def loss(p):
        return sum((a - b) ** 2 for a, b in zip(mlp_forward(X, *split(p))[0], Y))

    updated = sum((list(v) for v in mlp_step(W1, B1, W2, B2)), [])
    for i in range(len(params)):
        plus, minus = params.copy(), params.copy()
        plus[i] += 1e-5
        minus[i] -= 1e-5
        numerical = (loss(plus) - loss(minus)) / (2e-5)
        actual = (params[i] - updated[i]) / RATE
        if not math.isclose(numerical, actual, rel_tol=1e-6, abs_tol=1e-7):
            raise AssertionError(f"MLP gradient {i}: {numerical} != {actual}")


def emit_source():
    return """#![dialect(Rust)]
use nn::{Linear, Mlp, LayerNorm, Tensor};
fn emit(name: &str, values: &[f64]) { for v in values { println!("{} {}", name, v); } }
fn main() {
let x = Tensor::try_cpu(&[1.0,-0.5,-0.25,1.5],2,2).unwrap();
let y = Tensor::try_cpu(&[0.5,-1.0,1.25,0.25],2,2).unwrap();
let a = Linear::try_new(Tensor::try_cpu(&[0.25,-0.5,0.125,0.5,0.25,-0.375],2,3).unwrap(), Tensor::try_cpu(&[2.0,-2.0,1.5],1,3).unwrap()).unwrap();
let b = Linear::try_new(Tensor::try_cpu(&[0.5,-0.25,0.125,0.375,-0.5,0.75],3,2).unwrap(), Tensor::try_cpu(&[0.125,-0.25],1,2).unwrap()).unwrap();
let mut model = Mlp::try_new(a,b).unwrap();
emit("M0",model.try_forward(&x).unwrap().values());
model = model.try_step(&x,&y,0.001).unwrap();
emit("M1",model.try_forward(&x).unwrap().values());
for _ in 0..3 { model = model.try_step(&x,&y,0.001).unwrap(); }
emit("M4",model.try_forward(&x).unwrap().values());
let empty = Tensor::try_cpu(&[],0,2).unwrap();
assert!(model.try_forward(&empty).unwrap().values().is_empty());
assert!(model.try_step(&empty,&empty,0.001).is_ok());
assert!(model.try_step(&x,&y,f64::NAN).is_err());
let nx = Tensor::try_cpu(&[1.0,-0.5,2.0,-1.0,0.25,0.75],2,3).unwrap();
let ny = Tensor::try_cpu(&[0.25,-1.0,0.5,1.0,-0.25,0.75],2,3).unwrap();
let mut norm = LayerNorm::try_new(Tensor::try_cpu(&[1.25,-0.75,0.5],1,3).unwrap(),Tensor::try_cpu(&[0.125,-0.25,0.375],1,3).unwrap(),0.125).unwrap();
emit("N0",norm.try_forward(&nx).unwrap().values());
norm = norm.try_step(&nx,&ny,0.001).unwrap();
emit("N1",norm.try_forward(&nx).unwrap().values());
emit("G1",norm.gamma()); emit("B1",norm.beta());
for _ in 0..3 { norm = norm.try_step(&nx,&ny,0.001).unwrap(); }
emit("N4",norm.try_forward(&nx).unwrap().values());
emit("G4",norm.gamma()); emit("B4",norm.beta());
let empty_norm = Tensor::try_cpu(&[],0,3).unwrap();
assert!(norm.try_forward(&empty_norm).unwrap().values().is_empty());
assert!(norm.try_step(&empty_norm,&empty_norm,0.001).is_ok());
assert!(norm.try_step(&nx,&ny,f64::NAN).is_err());
let one = LayerNorm::try_new(Tensor::try_cpu(&[2.0],1,1).unwrap(),Tensor::try_cpu(&[3.0],1,1).unwrap(),9.094947017729282e-13).unwrap();
let v = Tensor::try_cpu(&[-0.0],1,1).unwrap();
assert!(one.try_forward(&v).unwrap().values()[0] == 3.0);
assert!(LayerNorm::try_new(Tensor::try_cpu(&[1.0],1,1).unwrap(),Tensor::try_cpu(&[0.0],1,1).unwrap(),0.0).is_err());
println!("BOUNDARIES_OK");
}"""


def torch_check(expected, required):
    try:
        import torch
    except ImportError:
        if required:
            raise SystemExit("PyTorch requested by --require-torch but unavailable")
        print("PyTorch unavailable; optional autograd comparison skipped")
        return
    torch.set_num_threads(1)

    def parameter(values, shape):
        return torch.tensor(values, dtype=torch.float64).reshape(shape).requires_grad_()

    x = torch.tensor(X, dtype=torch.float64).reshape(2, 2)
    y = torch.tensor(Y, dtype=torch.float64).reshape(2, 2)
    ps = [
        parameter(W1, (2, 3)),
        parameter(B1, (1, 3)),
        parameter(W2, (3, 2)),
        parameter(B2, (1, 2)),
    ]
    for step in range(5):
        out = (x @ ps[0] + ps[1]).relu() @ ps[2] + ps[3]
        if step in (0, 1, 4):
            close(f"PyTorch M{step}", out.detach().reshape(-1).tolist(), expected[f"M{step}"])
        if step == 4:
            break
        grads = torch.autograd.grad(((out - y) ** 2).sum(), ps)
        ps = [(p - RATE * g).detach().requires_grad_() for p, g in zip(ps, grads)]
    nx = torch.tensor(NX, dtype=torch.float64).reshape(2, 3)
    ny = torch.tensor(NY, dtype=torch.float64).reshape(2, 3)
    gamma, beta = parameter(GAMMA, (3,)), parameter(BETA, (3,))
    for step in range(5):
        out = torch.nn.functional.layer_norm(nx, (3,), gamma, beta, EPS)
        if step in (0, 1, 4):
            close(f"PyTorch N{step}", out.detach().reshape(-1).tolist(), expected[f"N{step}"])
        if step == 4:
            break
        gg, gb = torch.autograd.grad(((out - ny) ** 2).sum(), (gamma, beta))
        gamma = (gamma - RATE * gg).detach().requires_grad_()
        beta = (beta - RATE * gb).detach().requires_grad_()
    print(f"PyTorch {torch.__version__}: MLP and LayerNorm outputs match autograd within tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rattle_repo", type=Path)
    parser.add_argument("--require-torch", action="store_true")
    args = parser.parse_args()
    finite_difference()
    expected = {}
    state = (W1, B1, W2, B2)
    gamma, beta = GAMMA, BETA
    for step in range(5):
        if step in (0, 1, 4):
            expected[f"M{step}"] = mlp_forward(X, *state)[0]
            expected[f"N{step}"] = norm_forward(NX, gamma, beta)[0]
            if step:
                expected[f"G{step}"] = gamma
                expected[f"B{step}"] = beta
        if step < 4:
            state = mlp_step(*state)
            gamma, beta = norm_step(gamma, beta)
    with tempfile.TemporaryDirectory(prefix="boros-models-") as temp:
        source = Path(temp) / "main.rt"
        source.write_text(emit_source())
        binary = Path(temp) / "test"
        build(args.rattle_repo, binary, "models_test", source)
        lines = subprocess.check_output([str(binary)], text=True).splitlines()
    if not lines or lines[-1] != "BOUNDARIES_OK":
        raise AssertionError("boundary checks did not complete")
    actual = {}
    for line in lines[:-1]:
        name, value = line.split()
        actual.setdefault(name, []).append(float(value))
    if set(actual) != set(expected):
        raise AssertionError(f"unexpected output tags: {set(actual)} != {set(expected)}")
    for name in expected:
        close(name, actual[name], expected[name])
    print(
        "unproved MLP and LayerNorm forward and 1/4 updates match independent references; boundaries passed"
    )
    torch_check(expected, args.require_torch)


if __name__ == "__main__":
    main()
