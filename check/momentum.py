#!/usr/bin/env python3
"""Check momentum checkpoints and every update against ordered binary64 SGD."""

import argparse
import math
import random
import struct
import subprocess
import tempfile
from pathlib import Path

from toolchain import build

# Rows, features, outputs, steps, learning rate, momentum.
CASES = [
    (0, 3, 2, 2, 0.125, 0.75),
    (4, 0, 3, 4, 0.0625, 0.5),
    (1, 1, 1, 3, -0.0, -0.0),
    (3, 2, 4, 5, 0.01, 0.0),
    (5, 3, 7, 7, 0.015625, 0.9),
    (8, 4, 16, 6, 0.0125, 0.5),
    (2, 64, 64, 2, 0.001, 0.875),
]
LIMIT = 2**200
MAX = 2**64 - 1

PRELUDE = r"""
#![dialect(Rust)]
use boros::{Linear, Tensor};
use momentum::Momentum;
use std::io::{Read, Write};

fn emit(state: &Momentum, output: &mut Vec<u8>) {
    let bytes = state.to_bytes();
    let restored = Momentum::from_bytes(&bytes).unwrap();
    assert!(restored.to_bytes() == bytes);
    assert!(restored.steps() == state.steps());
    assert!(restored.rate().to_bits() == state.rate().to_bits());
    assert!(restored.beta().to_bits() == state.beta().to_bits());
    output.extend_from_slice(&bytes);
}

fn main() {
    let x = Tensor::full(1, 1, 1.0).unwrap();
    let mut saved = Vec::new();
    std::io::stdin().read_to_end(&mut saved).unwrap();
    if !saved.is_empty() {
        let loaded = Momentum::from_bytes(&saved).unwrap();
        let resumed = loaded.fit(&x, &x, 2).unwrap();
        let bytes = resumed.to_bytes();
        assert!(loaded.check_fit(&x, &x, 2, &bytes));
        std::io::stdout().write_all(&bytes).unwrap();
        return;
    }
    let mut output = Vec::new();
    let state = Momentum::new(Linear::zeros(1, 1).unwrap(), 0.125, 0.5).unwrap();
    let original = state.to_bytes();
    let first = state.step(&x, &x).unwrap();
    emit(&first, &mut output);
    let bytes = first.to_bytes();
    assert!(state.check_transition(&x, &x, &bytes));
    assert!(!state.check_transition(&x, &x, &original));
    assert!(!state.check_transition(&x, &x, &first.layer().to_bytes()));
    // A structurally valid checkpoint with one changed velocity bit must
    // fail replay even though its parameters are byte-for-byte correct.
    let mut changed = bytes.clone();
    changed[68] ^= 1;
    assert!(Momentum::from_bytes(&changed).is_some());
    assert!(!state.check_transition(&x, &x, &changed));
    assert!(!state.check_fit(&x, &x, 1, &changed));
    assert!(!state.check_fit(&x, &x, 2, &bytes));
    let mut wrong_step = bytes.clone();
    wrong_step[8] += 1;
    assert!(!state.check_transition(&x, &x, &wrong_step));
    for i in 0..bytes.len() {
        assert!(Momentum::from_bytes(&bytes[..i]).is_none());
    }
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(Momentum::from_bytes(&trailing).is_none());
    let wrong = Tensor::full(2, 1, 1.0).unwrap();
    assert!(state.step(&x, &wrong).is_none());
    assert!(state.fit(&x, &wrong, 0).is_none());
    assert!(!state.check_transition(&x, &wrong, &bytes));
    let huge = Tensor::full(1, 1, 1.6069380442589903e60).unwrap();
    assert!(state.step(&x, &huge).is_none());
    assert!(state.to_bytes() == original);
    let other = Linear::zeros(1, 2).unwrap();
    let incoming = Tensor::full(1, 2, 1.0).unwrap();
    let grad = backward::linear(&other, &x, &incoming).unwrap();
    assert!(state.apply(&grad).is_none());
    let overflow = Momentum::new(Linear::zeros(1, 1).unwrap(), 1.6069380442589903e60, 0.0).unwrap();
    assert!(overflow.step(&x, &x).is_none());
    // The first update lands exactly on the parameter bound. The next
    // velocity crosses it. A failed run must not publish its first state.
    let y = Tensor::full(1, 1, 8.034690221294951e59).unwrap();
    let edge = Momentum::new(Linear::zeros(1, 1).unwrap(), 1.0, 0.0).unwrap();
    let first = edge.fit(&x, &y, 1).unwrap();
    assert!(edge.fit(&x, &y, 2).is_none());
    assert!(!edge.check_fit(&x, &y, 2, &first.to_bytes()));
    assert!(edge.steps() == 0);
    for bad in [-1.0, 1.0, 2.0, f64::INFINITY, f64::NAN] {
        assert!(Momentum::new(Linear::zeros(1, 1).unwrap(), 0.25, bad).is_none());
    }
    for bad in [-1.0, 1.0e61, f64::INFINITY, f64::NAN] {
        assert!(Momentum::new(Linear::zeros(1, 1).unwrap(), bad, 0.5).is_none());
    }
"""


def layer(k, n, values):
    return b"BOROSLN1" + bytes((k, n)) + struct.pack(f"<{len(values)}d", *values)


def wire(k, n, count, rate, beta, params, velocity):
    header = b"BOROSMO1" + struct.pack("<Qdd", count, rate, beta)
    return header + layer(k, n, params) + layer(k, n, velocity)


def literal(value):
    bits = struct.unpack("<Q", struct.pack("<d", value))[0]
    return f"f64::from_bits({bits})"


def tensor(name, values, m, n):
    xs = ", ".join(map(literal, values))
    return f"let {name} = Tensor::cpu(&[{xs}], {m}, {n}).unwrap();"


def blob(values):
    return "&[" + ", ".join(map(str, values)) + "]"


def dot(x, w, m, k, n):
    result = [0.0] * (m * n)
    for i in range(m):
        for t in range(k):
            for j in range(n):
                result[i * n + j] += x[i * k + t] * w[t * n + j]
    return result


def forward(x, params, m, k, n):
    raw = dot(x, params, m, k, n)
    return [z + params[k * n + j % n] for j, z in enumerate(raw)]


def residual_grad(prediction, target):
    return [2.0 * (p - y) for p, y in zip(prediction, target, strict=True)]


def gradients(x, up, m, k, n):
    grad = [0.0] * ((k + 1) * n)
    for i in range(m):
        for j in range(n):
            g = up[i * n + j]
            grad[k * n + j] += g
            for t in range(k):
                grad[t * n + j] += x[i * k + t] * g
    return grad


def advance(p, v, grad, rate, beta):
    velocity = [beta * old + g for old, g in zip(v, grad, strict=True)]
    params = [old - rate * g for old, g in zip(p, velocity, strict=True)]
    return params, velocity



def wire_checks(source, expected):
    zero = [0.0, 0.0]
    signed = wire(1, 1, MAX - 1, -0.0, -0.0, [-0.0, 0.0], [0.0, -0.0])
    source.append(f"let signed = Momentum::from_bytes({blob(signed)}).unwrap();")
    source.append("""
    emit(&signed, &mut output);
    let last = signed.step(&x, &x).unwrap();
    assert!(last.steps() == u64::MAX);
    assert!(last.step(&x, &x).is_none());
    assert!(signed.fit(&x, &x, 2).is_none());
    assert!(last.fit(&x, &x, 0).unwrap().to_bytes() == last.to_bytes());
    assert!(!last.check_transition(&x, &x, &last.to_bytes()));
    emit(&last, &mut output);
    """)
    expected.append(("signed zero", signed))
    p, v = advance([-0.0, 0.0], [0.0, -0.0], [-2.0, -2.0], -0.0, -0.0)
    expected.append(("terminal count", wire(1, 1, MAX, -0.0, -0.0, p, v)))
    # These records have equal length but different matrix dimensions.
    mixed = b"BOROSMO1" + struct.pack("<Qdd", 4, 0.1, 0.2)
    mixed += layer(1, 2, zero * 2) + layer(3, 1, zero * 2)
    invalid = [mixed, layer(1, 1, zero), b"BOROSMO1"]
    good = wire(1, 1, 7, 0.125, 0.5, zero, zero)
    for offset in (0, 7, 32, 39, 40, 41, 58, 65, 66, 67):
        data = bytearray(good)
        data[offset] ^= 1
        invalid.append(data)
    for bad in (math.inf, -math.inf, math.nan, float(2 * LIMIT)):
        for offset in (16, 24, 42, 50, 68, 76):
            data = bytearray(good)
            struct.pack_into("<d", data, offset, bad)
            invalid.append(data)
    for rate, beta in ((-1.0, 0.0), (0.0, -1.0), (0.125, 1.0)):
        invalid.append(wire(1, 1, 1, rate, beta, zero, zero))
    for data in invalid:
        source.append(f"assert!(Momentum::from_bytes({blob(data)}).is_none());")


def torch_check(torch, x, y, params, history, shape):
    m, k, n, _, rate, beta = shape
    batch = torch.tensor(x, dtype=torch.float64).reshape(m, k)
    target = torch.tensor(y, dtype=torch.float64).reshape(m, n)
    w = torch.tensor(params[:k * n], dtype=torch.float64).reshape(k, n).requires_grad_()
    b = torch.tensor(params[k * n:], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.SGD([w, b], lr=rate, momentum=beta, foreach=False)
    for step, (p, v) in enumerate(history, start=1):
        optimizer.zero_grad(set_to_none=True)
        loss = ((batch @ w + b - target) ** 2).sum()
        loss.backward()
        optimizer.step()
        checks = [(p, [w, b])]
        if beta:
            checks.append((v, [optimizer.state[t]["momentum_buffer"] for t in (w, b)]))
        for values, tensors in checks:
            actual = [z for t in tensors for z in t.detach().reshape(-1).tolist()]
            for i, (a, b_ref) in enumerate(zip(actual, values, strict=True)):
                if not math.isclose(a, b_ref, rel_tol=1e-10, abs_tol=1e-12):
                    raise AssertionError(f"PyTorch mismatch for {shape}, step {step}, index {i}")


def linear_cases(source, expected, torch):
    rng = random.Random(3856)

    def draw(size):
        return [rng.uniform(-0.5, 0.5) for _ in range(size)]

    for shape in CASES:
        m, k, n, steps, rate, beta = shape
        x, y = draw(m * k), draw(m * n)
        size = (k + 1) * n
        source.extend(["{", tensor("x", x, m, k), tensor("y", y, m, n)])
        if k == 64:
            initial = [0.0] * size
            source.append(f"let layer = Linear::zeros({k}, {n}).unwrap();")
        else:
            initial = draw(size)
            source.extend([
                tensor("w", initial[:k * n], k, n), tensor("b", initial[k * n:], 1, n),
                "let layer = Linear::new(w, b).unwrap();",
            ])
        source.append(
            f"let mut s = Momentum::new(layer, {literal(rate)}, {literal(beta)}).unwrap();"
        )
        source.append(f"let whole = s.fit(&x, &y, {steps}).unwrap();")
        source.append(f"assert!(s.check_fit(&x, &y, {steps}, &whole.to_bytes()));")
        source.append("assert!(s.fit(&x, &y, 0).unwrap().to_bytes() == s.to_bytes());")
        source.append(f"for i in 0..{steps} {{")
        source.append("""
            let next = s.step(&x, &y).unwrap();
            let bytes = next.to_bytes();
            assert!(s.check_transition(&x, &y, &bytes));
            if s.beta() == 0.0 {
                let pred = s.layer().forward(&x).unwrap();
                let up = backward::squared_error(&pred, &y).unwrap();
                let grad = backward::linear(s.layer(), &x, &up).unwrap();
                let plain = grad.apply(s.layer(), s.rate()).unwrap();
                assert!(next.layer().to_bytes() == plain.to_bytes());
            }
            s = if i % 2 == 0 { Momentum::from_bytes(&bytes).unwrap() } else { next };
            emit(&s, &mut output);
        }
        assert!(s.to_bytes() == whole.to_bytes());
        }
        """)
        p, v = initial, [0.0] * size
        history = []
        for step in range(1, steps + 1):
            up = residual_grad(forward(x, p, m, k, n), y)
            p, v = advance(p, v, gradients(x, up, m, k, n), rate, beta)
            history.append((p, v))
            expected.append((f"{shape} step {step}", wire(k, n, step, rate, beta, p, v)))
        if torch is not None:
            torch_check(torch, x, y, initial, history, shape)



def network(source, expected):
    m, k, h, n = 3, 2, 3, 2
    rate, beta = 0.03125, 0.75
    x = [-1.0, 0.25, 0.0, -0.5, 1.0, 0.75]
    y = [0.5, -0.5, -1.0, 0.75, 0.0, 0.25]
    a = [0.5, -0.75, 0.0, 0.125, 0.25, -0.5, 0.25, 0.0, 0.125]
    b = [-0.25, 0.25, 0.5, -0.25, 0.5, 0.625, -0.125, 0.0]
    va, vb = [0.0] * len(a), [0.0] * len(b)
    source.extend(["{", tensor("x", x, m, k), tensor("y", y, m, n)])
    for label, width, out, params in (("a", k, h, a), ("b", h, n, b)):
        source.extend([
            tensor("w", params[:width * out], width, out),
            tensor("bias", params[width * out:], 1, out),
            f"let mut {label} = Momentum::new(Linear::new(w, bias).unwrap(), "
            f"{rate}, {beta}).unwrap();",
        ])
    source.append("""
        for _ in 0..4 {
            let (first, second) = momentum::mlp_step(&a, &b, &x, &y).unwrap();
            assert!(momentum::mlp_step(&a, &second, &x, &y).is_none());
            a = Momentum::from_bytes(&first.to_bytes()).unwrap();
            b = Momentum::from_bytes(&second.to_bytes()).unwrap();
            emit(&a, &mut output);
            emit(&b, &mut output);
        }
    }
    """)
    for step in range(1, 5):
        z = forward(x, a, m, k, h)
        hidden = [max(0.0, value) for value in z]
        up = residual_grad(forward(hidden, b, m, h, n), y)
        gb = gradients(hidden, up, m, h, n)
        wt = [b[j * n + i] for i in range(n) for j in range(h)]
        propagated = dot(up, wt, m, n, h)
        gated = [v if t > 0 else 0.0 for v, t in zip(propagated, z, strict=True)]
        ga = gradients(x, gated, m, k, h)
        a, va = advance(a, va, ga, rate, beta)
        b, vb = advance(b, vb, gb, rate, beta)
        expected.append((f"layer 1 step {step}", wire(k, h, step, rate, beta, a, va)))
        expected.append((f"layer 2 step {step}", wire(h, n, step, rate, beta, b, vb)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rattle_repo", type=Path)
    parser.add_argument("--torch", action="store_true", help="Also compare with torch.optim.SGD")
    args = parser.parse_args()
    torch = None
    if args.torch:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    source = [PRELUDE]
    first = wire(1, 1, 1, 0.125, 0.5, [0.25, 0.25], [-2.0, -2.0])
    expected = [("first update", first)]
    wire_checks(source, expected)
    linear_cases(source, expected, torch)
    network(source, expected)
    source.append("std::io::stdout().write_all(&output).unwrap();\n}")
    with tempfile.TemporaryDirectory(prefix="boros-momentum-") as folder:
        src = Path(folder) / "main.rt"
        src.write_text("\n".join(source))
        for mode in ("baseline", "optimized"):
            binary = Path(folder) / mode
            build(args.rattle_repo, binary, "momentum_test", src, mode=mode, typed=True)
            raw = subprocess.check_output([binary], input=b"", timeout=45)
            start = 0
            for name, record in expected:
                if raw[start:start + len(record)] != record:
                    raise AssertionError(f"{mode} momentum mismatch in {name}")
                start += len(record)
            if len(raw) != start:
                raise AssertionError(f"{mode} trailing checkpoint data")
            binary.with_suffix(".bin").write_bytes(raw[:len(first)])
            print(f"{mode}: {len(expected)} momentum states, {start} bytes, exact")
        # Restore a real file produced by the other executable, then continue
        # through two more updates, keeping nonzero velocity across processes.
        final = wire(1, 1, 3, 0.125, 0.5, [0.625, 0.625], [-1.0, -1.0])
        for saved, runner in (("baseline", "optimized"), ("optimized", "baseline")):
            with (Path(folder) / f"{saved}.bin").open("rb") as stream:
                actual = subprocess.check_output([Path(folder) / runner], stdin=stream, timeout=15)
            if actual != final:
                raise AssertionError(f"Wrong state on {saved} to {runner} resume")
        print("Checkpoint files resumed across both builds")
    if torch:
        print(f"{len(CASES)} Linear schedules also match PyTorch {torch.__version__}")


if __name__ == "__main__":
    main()
