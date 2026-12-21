#!/usr/bin/env python3
"""Check the kernel against its spec.

This is the same algorithm as `rattle/kernel/specs/Lib.antt` and the two loops in
`rattle/kernel/src`. Python floats are binary64, so on an IEEE platform the three
agree bit for bit, including the four-wide loop, because that loop adds
products back in lane order.

Rattle is not involved. Run this on any machine. The proved build is a
separate step, on x86-64 Linux, once `third_party/rattle` is linked.
"""

from __future__ import annotations

import math
import random
import struct
import sys


def bits(value: float) -> bytes:
    return struct.pack("<d", value)


def head(xs: list[float]) -> float:
    return xs[0] if xs else 0.0


def skip(n: int, xs: list[float]) -> list[float]:
    return xs[n:]


def dot_from(n: int, acc: float, left: int, a: list[float], b: list[float]) -> float:
    if left == 0 or not a:
        return acc
    return dot_from(n, acc + a[0] * head(b), left - 1, a[1:], skip(n, b))


def dot_pair(n: int, left: int, a: list[float], b: list[float]) -> float:
    return dot_from(n, 0.0, left, a, b)


def one_row(k: int, n: int, cols: int, a: list[float], b: list[float]) -> list[float]:
    if cols == 0:
        return []
    return [dot_pair(n, k, a, b)] + one_row(k, n, cols - 1, a, skip(1, b))


def rows(m: int, k: int, n: int, a: list[float], b: list[float]) -> list[float]:
    if m == 0:
        return []
    return one_row(k, n, n, a, b) + rows(m - 1, k, n, skip(k, a), b)


def matmul_spec(m: int, k: int, n: int, a: list[float], b: list[float]) -> list[float]:
    return rows(m, k, n, a, b)


def dot_scalar(xs: list[float], ys: list[float]) -> float:
    acc = 0.0
    for i in range(len(xs)):
        acc = acc + xs[i] * ys[i]
    return acc


def matmul_scalar(a: list[float], b: list[float], m: int, k: int, n: int) -> list[float]:
    out: list[float] = []
    for row in range(m):
        for col in range(n):
            acc = 0.0
            for t in range(k):
                acc = acc + a[row * k + t] * b[t * n + col]
            out.append(acc)
    return out


def dot_wide(xs: list[float], ys: list[float]) -> float:
    n = min(len(xs), len(ys))
    total = 0.0
    i = 0
    while i + 4 <= n:
        products = [xs[i + lane] * ys[i + lane] for lane in range(4)]
        total += products[0]
        total += products[1]
        total += products[2]
        total += products[3]
        i += 4
    while i < n:
        total += xs[i] * ys[i]
        i += 1
    return total


def matmul_wide(a: list[float], b: list[float], m: int, k: int, n: int) -> list[float]:
    out: list[float] = []
    for row in range(m):
        for col in range(n):
            total = 0.0
            t = 0
            while t + 4 <= k:
                products = [
                    a[row * k + t + lane] * b[(t + lane) * n + col] for lane in range(4)
                ]
                total += products[0]
                total += products[1]
                total += products[2]
                total += products[3]
                t += 4
            while t < k:
                total += a[row * k + t] * b[t * n + col]
                t += 1
            out.append(total)
    return out


def matmul_int(a: list[int], b: list[int], m: int, k: int, n: int) -> list[int]:
    out: list[int] = []
    for row in range(m):
        for col in range(n):
            acc = 0
            for t in range(k):
                acc += a[row * k + t] * b[t * n + col]
            out.append(acc)
    return out


def sum_from(acc: float, xs: list[float]) -> float:
    for value in xs:
        acc = acc + value
    return acc


def sum_spec(xs: list[float]) -> float:
    return sum_from(0.0, xs)


def relu_spec(xs: list[float]) -> list[float]:
    return [0.0 if x < 0.0 else x for x in xs]


def zip_add_spec(xs: list[float], ys: list[float]) -> list[float]:
    out: list[float] = []
    for x, y in zip(xs, ys):
        out.append(x + y)
    return out


def zip_mul_spec(xs: list[float], ys: list[float]) -> list[float]:
    return [x * y for x, y in zip(xs, ys)]


def add_bias_spec(n: int, rows: list[float], bias: list[float]) -> list[float]:
    if n == 0 or not rows:
        return []
    return zip_add_spec(rows[:n], bias) + add_bias_spec(n, rows[n:], bias)


def linear_spec(
    m: int, k: int, n: int, x: list[float], weight: list[float], bias: list[float]
) -> list[float]:
    return add_bias_spec(n, matmul_spec(m, k, n, x, weight), bias)


def sse_spec(pred: list[float], target: list[float]) -> float:
    acc = 0.0
    for left, right in zip(pred, target):
        diff = left - right
        acc = acc + diff * diff
    return acc


def sgd_spec(lr: float, values: list[float], grads: list[float]) -> list[float]:
    return [value - lr * grad for value, grad in zip(values, grads)]


def predict_spec(w: float, b: float, xs: list[float]) -> list[float]:
    return [w * x + b for x in xs]


def residual_spec(w: float, b: float, xs: list[float], ys: list[float]) -> list[float]:
    return [(w * x + b) - y for x, y in zip(xs, ys)]


def line_step_spec(
    w: float, b: float, xs: list[float], ys: list[float], lr: float
) -> tuple[float, float]:
    err = residual_spec(w, b, xs, ys)
    acc_w = 0.0
    acc_b = 0.0
    for e, x in zip(err, xs):
        acc_w = acc_w + e * x
        acc_b = acc_b + e
    return (w - lr * (acc_w * 2.0), b - lr * (acc_b * 2.0))


def same(left: list[float], right: list[float]) -> bool:
    return len(left) == len(right) and all(bits(x) == bits(y) for x, y in zip(left, right))


def check_case(m: int, k: int, n: int, a: list[float], b: list[float]) -> None:
    spec = matmul_spec(m, k, n, a, b)
    scalar = matmul_scalar(a, b, m, k, n)
    wide = matmul_wide(a, b, m, k, n)
    if not same(spec, scalar) or not same(scalar, wide):
        raise SystemExit(
            f"mismatch m={m} k={k} n={n}\n spec {spec}\n scalar {scalar}\n wide {wide}"
        )


def check_pointwise() -> None:
    values = [1.5, -2.0, 0.0, -0.0, 4.0]
    if not same(relu_spec(values), [1.5, 0.0, 0.0, -0.0, 4.0]):
        raise SystemExit(f"relu changed a non-negative value: {relu_spec(values)}")
    added = zip_add_spec(values, [1.0, 1.0, 1.0, 1.0, 1.0])
    if not same(added, [2.5, -1.0, 1.0, 1.0, 5.0]):
        raise SystemExit(f"zip add is {added}")
    subtracted = zip_sub_spec(values, [1.0, 1.0, 1.0, 1.0, 1.0])
    if not same(subtracted, [0.5, -3.0, -1.0, -1.0, 3.0]):
        raise SystemExit(f"zip sub is {subtracted}")
    multiplied = zip_mul_spec(values, [2.0, 2.0, 2.0, 2.0, 2.0])
    if not same(multiplied, [3.0, -4.0, 0.0, -0.0, 8.0]):
        raise SystemExit(f"zip mul is {multiplied}")
    if zip_mul_spec([], [1.0]) or zip_sub_spec([1.0], []):
        raise SystemExit("zip mul or sub kept a value past the shorter list")
    if sum_spec([1.0, 2.0, 3.0]) != 6.0:
        raise SystemExit("sum left the integers")
    if sse_spec([1.0, 2.0], [4.0, 0.0]) != 13.0:
        raise SystemExit("sse left the integers")
    stepped = sgd_spec(0.5, [4.0, 1.0], [2.0, -2.0])
    if not same(stepped, [3.0, 2.0]):
        raise SystemExit(f"sgd is {stepped}")

    layer = linear_spec(
        2,
        2,
        2,
        [1.0, 2.0, 3.0, 4.0],
        [1.0, 0.0, 0.0, 1.0],
        [1.0, 1.0],
    )
    if not same(layer, [2.0, 3.0, 4.0, 5.0]):
        raise SystemExit(f"linear demo is {layer}")
    activated = relu_spec([-1.0, 2.0, 4.0, 4.0])
    if not same(activated, [0.0, 2.0, 4.0, 4.0]):
        raise SystemExit(f"relu after a negative bias is {activated}")


def zeros(count: int) -> list[float]:
    return [0.0] * count


def zip_sub_spec(left: list[float], right: list[float]) -> list[float]:
    return [a - b for a, b in zip(left, right)]


def outer_spec(xs: list[float], err: list[float]) -> list[float]:
    out: list[float] = []
    for value in xs:
        out.extend(err_item * value for err_item in err)
    return out


def batch_grad_w(
    k: int, n: int, acc: list[float], x: list[float], err: list[float]
) -> list[float]:
    if not x or not err:
        return acc
    added = zip_add_spec(acc, outer_spec(x[:k], err[:n]))
    return batch_grad_w(k, n, added, x[k:], err[n:])


def batch_grad_b(n: int, acc: list[float], err: list[float]) -> list[float]:
    if not err:
        return acc
    return batch_grad_b(n, zip_add_spec(acc, err[:n]), err[n:])


def linear_step_parts(
    x: list[float],
    weight: list[float],
    bias: list[float],
    y: list[float],
    m: int,
    k: int,
    n: int,
    lr: float,
) -> tuple[list[float], list[float]]:
    pred = linear_spec(m, k, n, x, weight, bias)
    err = zip_sub_spec(pred, y)
    grad_w = [2.0 * value for value in batch_grad_w(k, n, zeros(k * n), x, err)]
    grad_b = [2.0 * value for value in batch_grad_b(n, zeros(n), err)]
    return sgd_spec(lr, weight, grad_w), sgd_spec(lr, bias, grad_b)


def linear_step_loop(
    x: list[float],
    weight: list[float],
    bias: list[float],
    y: list[float],
    m: int,
    k: int,
    n: int,
    lr: float,
) -> tuple[list[float], list[float]]:
    pred = linear_spec(m, k, n, x, weight, bias)
    acc_w = zeros(k * n)
    acc_b = zeros(n)
    for row in range(m):
        for t in range(k):
            for j in range(n):
                err = pred[row * n + j] - y[row * n + j]
                index = t * n + j
                acc_w[index] = acc_w[index] + err * x[row * k + t]
        for j in range(n):
            acc_b[j] = acc_b[j] + (pred[row * n + j] - y[row * n + j])
    new_w = [weight[i] - lr * (acc_w[i] * 2.0) for i in range(len(weight))]
    new_b = [bias[j] - lr * (acc_b[j] * 2.0) for j in range(len(bias))]
    return new_w, new_b


def dot_lists(xs: list[float], ys: list[float]) -> float:
    acc = 0.0
    for left, right in zip(xs, ys):
        acc = acc + left * right
    return acc


def relu_grad_all(pre: list[float], grad: list[float]) -> list[float]:
    return [value if 0.0 < gate else 0.0 for gate, value in zip(pre, grad)]


def upstream_row(n: int, weight: list[float], err: list[float]) -> list[float]:
    if not weight:
        return []
    return [dot_lists(weight[:n], err)] + upstream_row(n, weight[n:], err)


def back_rows(n: int, weight: list[float], err: list[float]) -> list[float]:
    if not err:
        return []
    return upstream_row(n, weight, err[:n]) + back_rows(n, weight, err[n:])


def mlp_forward(
    m: int,
    k: int,
    h: int,
    n: int,
    x: list[float],
    w1: list[float],
    b1: list[float],
    w2: list[float],
    b2: list[float],
) -> tuple[list[float], list[float], list[float]]:
    pre = linear_spec(m, k, h, x, w1, b1)
    hidden = relu_spec(pre)
    pred = linear_spec(m, h, n, hidden, w2, b2)
    return pre, hidden, pred


def mlp_step_parts(
    x: list[float],
    w1: list[float],
    b1: list[float],
    w2: list[float],
    b2: list[float],
    y: list[float],
    m: int,
    k: int,
    h: int,
    n: int,
    lr: float,
) -> tuple[tuple[list[float], list[float]], tuple[list[float], list[float]]]:
    pre, hidden, pred = mlp_forward(m, k, h, n, x, w1, b1, w2, b2)
    err = zip_sub_spec(pred, y)
    gated = relu_grad_all(pre, back_rows(n, w2, err))
    grad_w1 = [2.0 * value for value in batch_grad_w(k, h, zeros(k * h), x, gated)]
    grad_b1 = [2.0 * value for value in batch_grad_b(h, zeros(h), gated)]
    grad_w2 = [2.0 * value for value in batch_grad_w(h, n, zeros(h * n), hidden, err)]
    grad_b2 = [2.0 * value for value in batch_grad_b(n, zeros(n), err)]
    return (
        (sgd_spec(lr, w1, grad_w1), sgd_spec(lr, b1, grad_b1)),
        (sgd_spec(lr, w2, grad_w2), sgd_spec(lr, b2, grad_b2)),
    )


def mlp_step_loop(
    x: list[float],
    w1: list[float],
    b1: list[float],
    w2: list[float],
    b2: list[float],
    y: list[float],
    m: int,
    k: int,
    h: int,
    n: int,
    lr: float,
) -> tuple[tuple[list[float], list[float]], tuple[list[float], list[float]]]:
    pre, hidden, pred = mlp_forward(m, k, h, n, x, w1, b1, w2, b2)
    gated: list[float] = []
    for row in range(m):
        for t in range(h):
            dot = 0.0
            for j in range(n):
                err = pred[row * n + j] - y[row * n + j]
                dot = dot + err * w2[t * n + j]
            gated.append(dot if 0.0 < pre[row * h + t] else 0.0)
    acc_w1 = zeros(k * h)
    acc_b1 = zeros(h)
    acc_w2 = zeros(h * n)
    acc_b2 = zeros(n)
    for row in range(m):
        for t in range(k):
            for j in range(h):
                index = t * h + j
                acc_w1[index] = acc_w1[index] + gated[row * h + j] * x[row * k + t]
        for j in range(h):
            acc_b1[j] = acc_b1[j] + gated[row * h + j]
        for t in range(h):
            for j in range(n):
                err = pred[row * n + j] - y[row * n + j]
                index = t * n + j
                acc_w2[index] = acc_w2[index] + err * hidden[row * h + t]
        for j in range(n):
            acc_b2[j] = acc_b2[j] + (pred[row * n + j] - y[row * n + j])
    return (
        (
            [w1[i] - lr * (acc_w1[i] * 2.0) for i in range(len(w1))],
            [b1[j] - lr * (acc_b1[j] * 2.0) for j in range(len(b1))],
        ),
        (
            [w2[i] - lr * (acc_w2[i] * 2.0) for i in range(len(w2))],
            [b2[j] - lr * (acc_b2[j] * 2.0) for j in range(len(b2))],
        ),
    )


def params_same(
    left: tuple[tuple[list[float], list[float]], tuple[list[float], list[float]]],
    right: tuple[tuple[list[float], list[float]], tuple[list[float], list[float]]],
) -> bool:
    return (
        same(left[0][0], right[0][0])
        and same(left[0][1], right[0][1])
        and same(left[1][0], right[1][0])
        and same(left[1][1], right[1][1])
    )


def check_mlp() -> None:
    blocked = relu_grad_all([0.0, 1.0, -2.0], [5.0, 6.0, 7.0])
    if not same(blocked, [0.0, 6.0, 0.0]):
        raise SystemExit(f"relu gate is {blocked}")

    samples = [1.0, 0.0, 0.0, 1.0]
    targets = [1.0, 0.0, 0.0, 1.0]
    zeros4 = [0.0, 0.0, 0.0, 0.0]
    zero_b = [0.0, 0.0]
    _pre, _hidden, at_zero = mlp_forward(2, 2, 2, 2, samples, zeros4, zero_b, zeros4, zero_b)
    if sse_spec(at_zero, targets) != 2.0:
        raise SystemExit("zero mlp loss is not 2")
    eye = [1.0, 0.0, 0.0, 1.0]
    _pre, _hidden, at_truth = mlp_forward(2, 2, 2, 2, samples, eye, zero_b, eye, zero_b)
    if sse_spec(at_truth, targets) != 0.0:
        raise SystemExit("identity mlp loss is not 0")
    spec = mlp_step_parts(samples, zeros4, zero_b, zeros4, zero_b, targets, 2, 2, 2, 2, 0.001)
    loop = mlp_step_loop(samples, zeros4, zero_b, zeros4, zero_b, targets, 2, 2, 2, 2, 0.001)
    if not params_same(spec, loop):
        raise SystemExit(f"mlp step spec {spec} loop {loop}")
    if not same(loop[0][0], zeros4) or not same(loop[0][1], zero_b) or not same(loop[1][0], zeros4):
        raise SystemExit(f"zero pre-activation moved the first layer: {loop}")
    if not (loop[1][1][0] > 0.0 and loop[1][1][1] > 0.0):
        raise SystemExit(f"output bias did not move: {loop[1][1]}")
    _pre, _hidden, after_pred = mlp_forward(
        2, 2, 2, 2, samples, loop[0][0], loop[0][1], loop[1][0], loop[1][1]
    )
    after = sse_spec(after_pred, targets)
    if not after < 2.0:
        raise SystemExit(f"mlp step did not lower the loss: {after}")
    print(f"mlp loss 2 then {after} then 0")

    # Eight steps from the zero network, the same count as //examples/train:train.
    # Each step is `mlp_step`. The loss at the end is below the start.
    demo_steps = 8
    spec_w1, spec_b1, spec_w2, spec_b2 = zeros4, zero_b, zeros4, zero_b
    loop_w1, loop_b1, loop_w2, loop_b2 = zeros4, zero_b, zeros4, zero_b
    for _ in range(demo_steps):
        spec_step = mlp_step_parts(
            samples, spec_w1, spec_b1, spec_w2, spec_b2, targets, 2, 2, 2, 2, 0.001
        )
        loop_step = mlp_step_loop(
            samples, loop_w1, loop_b1, loop_w2, loop_b2, targets, 2, 2, 2, 2, 0.001
        )
        if not params_same(spec_step, loop_step):
            raise SystemExit(f"mlp steps diverged: spec {spec_step} loop {loop_step}")
        ((spec_w1, spec_b1), (spec_w2, spec_b2)) = spec_step
        ((loop_w1, loop_b1), (loop_w2, loop_b2)) = loop_step
    _pre, _hidden, demo_pred = mlp_forward(
        2, 2, 2, 2, samples, loop_w1, loop_b1, loop_w2, loop_b2
    )
    demo_loss = sse_spec(demo_pred, targets)
    if not demo_loss < 2.0:
        raise SystemExit(f"mlp after {demo_steps} steps is not below 2: {demo_loss}")

    # A negative pre-activation stays blocked. A positive one moves both layers.
    spec = mlp_step_parts([1.0], [-2.0], [0.0], [3.0], [1.0], [0.0], 1, 1, 1, 1, 0.001)
    loop = mlp_step_loop([1.0], [-2.0], [0.0], [3.0], [1.0], [0.0], 1, 1, 1, 1, 0.001)
    if not params_same(spec, loop):
        raise SystemExit("blocked relu disagreed")
    if not same(loop[0][0], [-2.0]) or not same(loop[0][1], [0.0]):
        raise SystemExit(f"negative pre-activation moved layer 1: {loop[0]}")
    spec = mlp_step_parts([2.0], [1.0], [0.0], [1.0], [0.0], [0.0], 1, 1, 1, 1, 0.001)
    loop = mlp_step_loop([2.0], [1.0], [0.0], [1.0], [0.0], [0.0], 1, 1, 1, 1, 0.001)
    if not params_same(spec, loop):
        raise SystemExit("open relu disagreed")
    if not (loop[0][0][0] < 1.0 and loop[1][0][0] < 1.0):
        raise SystemExit(f"open relu did not move both layers: {loop}")

    rng = random.Random(3)
    for _ in range(20):
        m = rng.randrange(0, 5)
        k = rng.randrange(0, 5)
        h = rng.randrange(1, 5)
        n = rng.randrange(1, 5)
        x = [float(rng.randrange(-3, 4)) for _ in range(m * k)]
        w1 = [float(rng.randrange(-3, 4)) for _ in range(k * h)]
        b1 = [float(rng.randrange(-3, 4)) for _ in range(h)]
        w2 = [float(rng.randrange(-3, 4)) for _ in range(h * n)]
        b2 = [float(rng.randrange(-3, 4)) for _ in range(n)]
        y = [float(rng.randrange(-3, 4)) for _ in range(m * n)]
        spec = mlp_step_parts(x, w1, b1, w2, b2, y, m, k, h, n, 0.001)
        loop = mlp_step_loop(x, w1, b1, w2, b2, y, m, k, h, n, 0.001)
        if not params_same(spec, loop):
            raise SystemExit("mlp gradient disagreed with the spec")


def check_layer() -> None:
    samples = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    targets = [2.0, 3.0, 4.0, 5.0, 5.0, 7.0]
    true_w = [1.0, 2.0, 3.0, 4.0]
    true_b = [1.0, 1.0]
    at_truth = linear_spec(3, 2, 2, samples, true_w, true_b)
    if not same(at_truth, targets):
        raise SystemExit(f"true layer predicted {at_truth}")
    if sse_spec(linear_spec(3, 2, 2, samples, [0.0] * 4, [0.0, 0.0]), targets) != 128.0:
        raise SystemExit("zero layer loss is not 128")
    spec = linear_step_parts(samples, [0.0] * 4, [0.0, 0.0], targets, 3, 2, 2, 0.001)
    loop = linear_step_loop(samples, [0.0] * 4, [0.0, 0.0], targets, 3, 2, 2, 0.001)
    if not same(spec[0], loop[0]) or not same(spec[1], loop[1]):
        raise SystemExit(f"layer step spec {spec} loop {loop}")
    after = sse_spec(linear_spec(3, 2, 2, samples, loop[0], loop[1]), targets)
    if not after < 128.0:
        raise SystemExit(f"layer step did not lower the loss: {after}")
    print(f"linear loss 128 then {after} then 0")

    rng = random.Random(2)
    for _ in range(20):
        m = rng.randrange(0, 5)
        k = rng.randrange(0, 5)
        n = rng.randrange(0, 5)
        x = [float(rng.randrange(-3, 4)) for _ in range(m * k)]
        weight = [float(rng.randrange(-3, 4)) for _ in range(k * n)]
        bias = [float(rng.randrange(-3, 4)) for _ in range(n)]
        y = [float(rng.randrange(-3, 4)) for _ in range(m * n)]
        spec = linear_step_parts(x, weight, bias, y, m, k, n, 0.001)
        loop = linear_step_loop(x, weight, bias, y, m, k, n, 0.001)
        if not same(spec[0], loop[0]) or not same(spec[1], loop[1]):
            raise SystemExit("layer gradient disagreed with the outer-product spec")


def check_line() -> None:
    xs = [1.0, 2.0, 3.0]
    ys = [3.0, 5.0, 7.0]
    start = sse_spec(predict_spec(0.0, 0.0, xs), ys)
    exact = sse_spec(predict_spec(2.0, 1.0, xs), ys)
    if start != 83.0 or exact != 0.0:
        raise SystemExit(f"line loss is {start} at zero and {exact} at 2x+1")
    weight, bias = line_step_spec(0.0, 0.0, xs, ys, 0.001)
    # The spec names the residual twice. The loop accumulates it once.
    # Both have to be the same binary64 value.
    err = residual_spec(0.0, 0.0, xs, ys)
    again = (
        0.0 - 0.001 * (sum_from(0.0, [e * x for e, x in zip(err, xs)]) * 2.0),
        0.0 - 0.001 * (sum_spec(err) * 2.0),
    )
    if weight != again[0] or bias != again[1]:
        raise SystemExit(f"line step {weight, bias} disagrees with {again}")
    after = sse_spec(predict_spec(weight, bias, xs), ys)
    if not after < start or not weight > 0.0 or not bias > 0.0:
        raise SystemExit(f"step did not improve the line: w={weight} b={bias} sse={after}")
    print(f"line loss {start} then {exact}")

    rng = random.Random(1)
    for _ in range(20):
        w = float(rng.randrange(-5, 6))
        b = float(rng.randrange(-5, 6))
        lr = 0.001
        count = rng.randrange(0, 9)
        sample_x = [float(rng.randrange(-5, 6)) for _ in range(count)]
        sample_y = [float(rng.randrange(-5, 6)) for _ in range(count)]
        once = line_step_spec(w, b, sample_x, sample_y, lr)
        err = residual_spec(w, b, sample_x, sample_y)
        twice = (
            w - lr * (sum_from(0.0, [e * x for e, x in zip(err, sample_x)]) * 2.0),
            b - lr * (sum_spec(err) * 2.0),
        )
        if once != twice:
            raise SystemExit("line step disagreed with the residual formula")


def pow_f(base: float, steps: int) -> float:
    acc = 1.0
    for _ in range(steps):
        acc = acc * base
    return acc


def adam_spec(
    param: list[float],
    moment: list[float],
    second: list[float],
    grad: list[float],
    lr: float,
    b1: float,
    b2: float,
    eps: float,
    t: int,
) -> tuple[list[float], list[float], list[float]]:
    d1 = 1.0 - pow_f(b1, t)
    d2 = 1.0 - pow_f(b2, t)
    out_p: list[float] = []
    out_m: list[float] = []
    out_v: list[float] = []
    for p, m, v, g in zip(param, moment, second, grad):
        m1 = b1 * m + (1.0 - b1) * g
        v1 = b2 * v + (1.0 - b2) * (g * g)
        mhat = m1 / d1
        vhat = v1 / d2
        out_p.append(p - lr * (mhat / (math.sqrt(vhat) + eps)))
        out_m.append(m1)
        out_v.append(v1)
    return out_p, out_m, out_v


def adam_loop(
    param: list[float],
    moment: list[float],
    second: list[float],
    grad: list[float],
    lr: float,
    b1: float,
    b2: float,
    eps: float,
    t: int,
) -> tuple[list[float], list[float], list[float]]:
    pow_b1 = 1.0
    pow_b2 = 1.0
    s = 0
    while s < t:
        pow_b1 = pow_b1 * b1
        pow_b2 = pow_b2 * b2
        s += 1
    d1 = 1.0 - pow_b1
    d2 = 1.0 - pow_b2
    out_p: list[float] = []
    out_m: list[float] = []
    out_v: list[float] = []
    i = 0
    while i < len(param):
        g = grad[i]
        m1 = b1 * moment[i] + (1.0 - b1) * g
        v1 = b2 * second[i] + (1.0 - b2) * (g * g)
        mhat = m1 / d1
        vhat = v1 / d2
        out_p.append(param[i] - lr * (mhat / (math.sqrt(vhat) + eps)))
        out_m.append(m1)
        out_v.append(v1)
        i += 1
    return out_p, out_m, out_v


def triples_same(
    left: tuple[list[float], list[float], list[float]],
    right: tuple[list[float], list[float], list[float]],
) -> bool:
    return same(left[0], right[0]) and same(left[1], right[1]) and same(left[2], right[2])


def check_adam() -> None:
    # Every operation below is exact in binary64. t = 1, zero moments.
    # m = 0.25, v = 0.125, mhat = 0.5, vhat = 0.25, root = 0.5,
    # step = 0.25, param = 0.75.
    zero_state = adam_spec([1.0], [0.0], [0.0], [0.5], 0.5, 0.5, 0.5, 0.5, 1)
    if not triples_same(zero_state, ([0.75], [0.25], [0.125])):
        raise SystemExit(f"adam from zero moments is {zero_state}")
    if not triples_same(zero_state, adam_loop([1.0], [0.0], [0.0], [0.5], 0.5, 0.5, 0.5, 0.5, 1)):
        raise SystemExit("adam loop disagreed on the zero-moment step")

    # t = 2. b^2 = 0.25, so the denominator is 0.75.
    # m = 0.75, v = 0.75, both hats are 1, and the parameter goes 4 - 1 = 3.
    second_step = adam_spec([4.0], [0.5], [0.5], [1.0], 2.0, 0.5, 0.5, 1.0, 2)
    if not triples_same(second_step, ([3.0], [0.75], [0.75])):
        raise SystemExit(f"adam at t = 2 is {second_step}")
    if not triples_same(second_step, adam_loop([4.0], [0.5], [0.5], [1.0], 2.0, 0.5, 0.5, 1.0, 2)):
        raise SystemExit("adam loop disagreed at t = 2")

    # The second gradient is zero, so that parameter stays put. Its divisor is eps.
    held = adam_spec([1.0, 2.0], [0.0, 0.0], [0.0, 0.0], [0.5, 0.0], 0.5, 0.5, 0.5, 0.5, 1)
    if not triples_same(held, ([0.75, 2.0], [0.25, 0.0], [0.125, 0.0])):
        raise SystemExit(f"adam on two values is {held}")
    if adam_spec([], [1.0], [1.0], [1.0], 0.5, 0.5, 0.5, 0.5, 1) != ([], [], []):
        raise SystemExit("adam kept a value past the shorter list")

    # 0.9, 0.999, and 1e-8 are inside the bound. This is not a PyTorch comparison.
    usual = adam_spec([0.1], [0.0], [0.0], [-0.2], 0.001, 0.9, 0.999, 1e-8, 1)
    if not triples_same(usual, adam_loop([0.1], [0.0], [0.0], [-0.2], 0.001, 0.9, 0.999, 1e-8, 1)):
        raise SystemExit(f"adam disagreed on the usual hyperparameters: {usual}")
    if not all(math.isfinite(x) for row in usual for x in row):
        raise SystemExit(f"adam was not finite: {usual}")

    rng = random.Random(4)
    betas = [0.0, 0.5, 0.9, 0.999]
    for _ in range(20):
        count = rng.randrange(0, 5)
        param = [float(rng.randrange(-3, 4)) for _ in range(count)]
        moment = [float(rng.randrange(-3, 4)) for _ in range(count)]
        second = [float(rng.randrange(0, 4)) for _ in range(count)]
        grad = [float(rng.randrange(-3, 4)) for _ in range(count)]
        lr = float(rng.randrange(-2, 3))
        b1 = betas[rng.randrange(0, len(betas))]
        b2 = betas[rng.randrange(0, len(betas))]
        eps = 1e-8 if rng.randrange(0, 2) == 0 else 0.25
        step = rng.randrange(1, 6)
        spec = adam_spec(param, moment, second, grad, lr, b1, b2, eps, step)
        loop = adam_loop(param, moment, second, grad, lr, b1, b2, eps, step)
        if not triples_same(spec, loop):
            raise SystemExit("adam loop disagreed with the spec")


def adam_two_spec(
    param: list[float],
    moment: list[float],
    second: list[float],
    grad1: list[float],
    grad2: list[float],
    lr: float,
    b1: float,
    b2: float,
    eps: float,
) -> tuple[list[float], list[float], list[float]]:
    first = adam_spec(param, moment, second, grad1, lr, b1, b2, eps, 1)
    return adam_spec(first[0], first[1], first[2], grad2, lr, b1, b2, eps, 2)


def adam_two_loop(
    param: list[float],
    moment: list[float],
    second: list[float],
    grad1: list[float],
    grad2: list[float],
    lr: float,
    b1: float,
    b2: float,
    eps: float,
) -> tuple[list[float], list[float], list[float]]:
    # The second update is written out. It is not a second call into a
    # helper whose 2^200 requirement the first step's result can miss.
    first = adam_loop(param, moment, second, grad1, lr, b1, b2, eps, 1)
    pow_b1 = 1.0
    pow_b2 = 1.0
    s = 0
    while s < 2:
        pow_b1 = pow_b1 * b1
        pow_b2 = pow_b2 * b2
        s += 1
    d1 = 1.0 - pow_b1
    d2 = 1.0 - pow_b2
    out_p: list[float] = []
    out_m: list[float] = []
    out_v: list[float] = []
    i = 0
    while i < len(first[0]):
        g = grad2[i]
        m2 = b1 * first[1][i] + (1.0 - b1) * g
        v2 = b2 * first[2][i] + (1.0 - b2) * (g * g)
        mhat = m2 / d1
        vhat = v2 / d2
        out_p.append(first[0][i] - lr * (mhat / (math.sqrt(vhat) + eps)))
        out_m.append(m2)
        out_v.append(v2)
        i += 1
    return out_p, out_m, out_v


def check_adam_two() -> None:
    # Step 1 ends at param 0.75, moment 0.25, second moment 0.125.
    # Step 2, same gradient: moment 0.375, second moment 0.1875,
    # both hats 0.5 and 0.25, and the parameter goes 0.75 - 0.25 = 0.5.
    # Every value is an exact binary64 number.
    hand = adam_two_spec([1.0], [0.0], [0.0], [0.5], [0.5], 0.5, 0.5, 0.5, 0.5)
    if not triples_same(hand, ([0.5], [0.375], [0.1875])):
        raise SystemExit(f"adam two steps is {hand}")
    if not triples_same(hand, adam_two_loop([1.0], [0.0], [0.0], [0.5], [0.5], 0.5, 0.5, 0.5, 0.5)):
        raise SystemExit("adam two-step loop disagreed on the hand value")

    usual = adam_two_spec([0.1], [0.0], [0.0], [-0.2], [0.1], 0.001, 0.9, 0.999, 1e-8)
    if not triples_same(
        usual, adam_two_loop([0.1], [0.0], [0.0], [-0.2], [0.1], 0.001, 0.9, 0.999, 1e-8)
    ):
        raise SystemExit(f"adam two steps disagreed on the usual hyperparameters: {usual}")
    if not all(math.isfinite(x) for row in usual for x in row):
        raise SystemExit(f"adam two steps was not finite: {usual}")

    rng = random.Random(6)
    betas = [0.0, 0.5, 0.9, 0.999]
    for _ in range(20):
        count = rng.randrange(0, 5)
        param = [float(rng.randrange(-3, 4)) for _ in range(count)]
        moment = [float(rng.randrange(-3, 4)) for _ in range(count)]
        second = [float(rng.randrange(0, 4)) for _ in range(count)]
        grad1 = [float(rng.randrange(-3, 4)) for _ in range(count)]
        grad2 = [float(rng.randrange(-3, 4)) for _ in range(count)]
        lr = float(rng.randrange(-2, 3))
        b1 = betas[rng.randrange(0, len(betas))]
        b2 = betas[rng.randrange(0, len(betas))]
        eps = 1e-8 if rng.randrange(0, 2) == 0 else 0.25
        spec = adam_two_spec(param, moment, second, grad1, grad2, lr, b1, b2, eps)
        loop = adam_two_loop(param, moment, second, grad1, grad2, lr, b1, b2, eps)
        if not triples_same(spec, loop):
            raise SystemExit("adam two-step loop disagreed with the spec")


def scale_by(weight: float, values: list[float]) -> list[float]:
    return [weight * value for value in values]


def shift_by(bias: float, values: list[float]) -> list[float]:
    return [value + bias for value in values]


def loss_grad(pred: list[float], target: list[float]) -> list[float]:
    return [(left - right) * 2.0 for left, right in zip(pred, target)]


def stack_step_spec(
    weight: float, bias: float, inputs: list[float], targets: list[float], lr: float
) -> tuple[float, float]:
    pred = shift_by(bias, scale_by(weight, inputs))
    upstream = loss_grad(pred, targets)
    grad_w = 0.0
    for value, entry in zip(upstream, inputs):
        grad_w = grad_w + value * entry
    grad_b = 0.0
    for value in upstream:
        grad_b = grad_b + value
    return (weight - lr * grad_w, bias - lr * grad_b)


def stack_step_loop(
    weight: float, bias: float, inputs: list[float], targets: list[float], lr: float
) -> tuple[float, float]:
    hidden = scale_by(weight, inputs)
    pred = shift_by(bias, hidden)
    upstream = loss_grad(pred, targets)
    grad_b = 0.0
    passed = []
    for value in upstream:
        grad_b = grad_b + value
        passed.append(value)
    grad_w = 0.0
    for value, entry in zip(passed, inputs):
        grad_w = grad_w + value * entry
    return (weight - lr * grad_w, bias - lr * grad_b)


def check_caller() -> None:
    inputs = [1.0, 2.0]
    targets = [2.0, 4.0]
    spec = stack_step_spec(0.0, 0.0, inputs, targets, 0.001)
    loop = stack_step_loop(0.0, 0.0, inputs, targets, 0.001)
    if spec != loop:
        raise SystemExit(f"caller step spec {spec} loop {loop}")
    start = sse_spec(shift_by(0.0, scale_by(0.0, inputs)), targets)
    if start != 20.0:
        raise SystemExit(f"caller loss at zero is {start}")
    exact = sse_spec(shift_by(0.0, scale_by(2.0, inputs)), targets)
    if exact != 0.0:
        raise SystemExit(f"caller loss at 2x is {exact}")
    after = sse_spec(shift_by(spec[1], scale_by(spec[0], inputs)), targets)
    if not after < start:
        raise SystemExit(f"caller step did not lower the loss: {after}")
    # The trainer's update is the subtraction, not a second formula.
    pred = shift_by(0.0, scale_by(0.0, inputs))
    upstream = loss_grad(pred, targets)
    grad_w = 0.0
    for value, entry in zip(upstream, inputs):
        grad_w = grad_w + value * entry
    grad_b = sum(upstream)
    if spec != (0.0 - 0.001 * grad_w, 0.0 - 0.001 * grad_b):
        raise SystemExit("caller update is not value - lr * grad")

    rng = random.Random(5)
    for _ in range(20):
        count = rng.randrange(0, 5)
        weight = float(rng.randrange(-3, 4))
        bias = float(rng.randrange(-3, 4))
        xs = [float(rng.randrange(-3, 4)) for _ in range(count)]
        ys = [float(rng.randrange(-3, 4)) for _ in range(count)]
        spec = stack_step_spec(weight, bias, xs, ys, 0.001)
        loop = stack_step_loop(weight, bias, xs, ys, 0.001)
        if spec != loop:
            raise SystemExit("caller gradient disagreed with the spec")

    # Both values are local. The product is what shift_forward receives.
    # 2^41 * 2^40 = 2^81, past 2^80 and inside 2^160. The corner
    # 2^80 * 2^80 = 2^160. The update on each is value - lr * grad.
    products = [
        (float(2**41), [float(2**40)], float(2**81)),
        (float(2**80), [float(2**80)], float(2**160)),
    ]
    for weight, xs, product in products:
        hidden = scale_by(weight, xs)
        if hidden != [product]:
            raise SystemExit(f"scale product is {hidden}")
        if not (float(2**80) < product <= float(2**160)):
            raise SystemExit(f"product {product} is outside the shift activation bound")
        spec = stack_step_spec(weight, 0.0, xs, [0.0], 1.0)
        loop = stack_step_loop(weight, 0.0, xs, [0.0], 1.0)
        if spec != loop:
            raise SystemExit(f"shift product spec {spec} loop {loop}")
        upstream = loss_grad(shift_by(0.0, hidden), [0.0])
        grad_w = 0.0
        for value, entry in zip(upstream, xs):
            grad_w = grad_w + value * entry
        grad_b = 0.0
        for value in upstream:
            grad_b = grad_b + value
        if spec != (weight - 1.0 * grad_w, 0.0 - 1.0 * grad_b):
            raise SystemExit("shift product update is not value - lr * grad")


def layer_norm_spec(
    values: list[float],
    gamma: list[float],
    beta: list[float],
    eps: float,
    rows: int,
    cols: int,
) -> list[float]:
    n = float(len(gamma))
    out: list[float] = []
    rest = values
    left = rows
    while left > 0:
        row = rest[:cols]
        rest = rest[cols:]
        mean = 0.0
        for value in row:
            mean = mean + value
        mean = mean / n
        var = 0.0
        for value in row:
            diff = value - mean
            var = var + diff * diff
        var = var / n
        rstd = 1.0 / math.sqrt(var + eps)
        for value, weight, shift in zip(row, gamma, beta):
            xhat = (value - mean) * rstd
            out.append(xhat * weight + shift)
        left -= 1
    return out


def layer_norm_loop(
    values: list[float],
    gamma: list[float],
    beta: list[float],
    eps: float,
    rows: int,
    cols: int,
) -> list[float]:
    n = 0.0
    t = 0
    while t < cols:
        n = n + 1.0
        t += 1
    out: list[float] = []
    row = 0
    while row < rows:
        total = 0.0
        c = 0
        while c < cols:
            total = total + values[row * cols + c]
            c += 1
        mean = total / n
        sq = 0.0
        c = 0
        while c < cols:
            diff = values[row * cols + c] - mean
            sq = sq + diff * diff
            c += 1
        var = sq / n
        rstd = 1.0 / math.sqrt(var + eps)
        c = 0
        while c < cols:
            xhat = (values[row * cols + c] - mean) * rstd
            out.append(xhat * gamma[c] + beta[c])
            c += 1
        row += 1
    return out


def layer_norm_backward_spec(
    values: list[float],
    gamma: list[float],
    eps: float,
    upstream: list[float],
    rows: int,
    cols: int,
) -> tuple[list[float], list[float], list[float]]:
    n = float(len(gamma))
    dx: list[float] = []
    acc_g = [0.0] * cols
    acc_b = [0.0] * cols
    rest = values
    up_rest = upstream
    left = rows
    while left > 0:
        row = rest[:cols]
        up = up_rest[:cols]
        rest = rest[cols:]
        up_rest = up_rest[cols:]
        mean = 0.0
        for value in row:
            mean = mean + value
        mean = mean / n
        var = 0.0
        for value in row:
            diff = value - mean
            var = var + diff * diff
        var = var / n
        rstd = 1.0 / math.sqrt(var + eps)
        xhat = [(value - mean) * rstd for value in row]
        dxhat = [grad * weight for grad, weight in zip(up, gamma)]
        sum_dxhat = 0.0
        for value in dxhat:
            sum_dxhat = sum_dxhat + value
        sum_prod = 0.0
        for left_v, right_v in zip(dxhat, xhat):
            sum_prod = sum_prod + left_v * right_v
        scale = rstd / n
        for hat, dhat in zip(xhat, dxhat):
            inside = n * dhat - sum_dxhat - hat * sum_prod
            dx.append(scale * inside)
        acc_g = [acc + grad * hat for acc, grad, hat in zip(acc_g, up, xhat)]
        acc_b = [acc + grad for acc, grad in zip(acc_b, up)]
        left -= 1
    return dx, acc_g, acc_b


def layer_norm_backward_loop(
    values: list[float],
    gamma: list[float],
    eps: float,
    upstream: list[float],
    rows: int,
    cols: int,
) -> tuple[list[float], list[float], list[float]]:
    n = 0.0
    t = 0
    while t < cols:
        n = n + 1.0
        t += 1
    dx: list[float] = []
    xhat_all: list[float] = []
    row = 0
    while row < rows:
        total = 0.0
        c = 0
        while c < cols:
            total = total + values[row * cols + c]
            c += 1
        mean = total / n
        sq = 0.0
        c = 0
        while c < cols:
            diff = values[row * cols + c] - mean
            sq = sq + diff * diff
            c += 1
        var = sq / n
        rstd = 1.0 / math.sqrt(var + eps)
        xhat_row: list[float] = []
        dxhat_row: list[float] = []
        sum_dxhat = 0.0
        sum_prod = 0.0
        c = 0
        while c < cols:
            xhat = (values[row * cols + c] - mean) * rstd
            dxhat = upstream[row * cols + c] * gamma[c]
            xhat_row.append(xhat)
            xhat_all.append(xhat)
            dxhat_row.append(dxhat)
            sum_dxhat = sum_dxhat + dxhat
            sum_prod = sum_prod + dxhat * xhat
            c += 1
        scale = rstd / n
        c = 0
        while c < cols:
            inside = n * dxhat_row[c] - sum_dxhat - xhat_row[c] * sum_prod
            dx.append(scale * inside)
            c += 1
        row += 1
    dgamma: list[float] = []
    dbeta: list[float] = []
    c = 0
    while c < cols:
        acc_g = 0.0
        acc_b = 0.0
        row = 0
        while row < rows:
            grad = upstream[row * cols + c]
            acc_g = acc_g + grad * xhat_all[row * cols + c]
            acc_b = acc_b + grad
            row += 1
        dgamma.append(acc_g)
        dbeta.append(acc_b)
        c += 1
    return dx, dgamma, dbeta


def layer_norm_step_spec(
    values: list[float],
    gamma: list[float],
    beta: list[float],
    target: list[float],
    eps: float,
    lr: float,
    rows: int,
    cols: int,
) -> tuple[list[float], list[float]]:
    pred = layer_norm_spec(values, gamma, beta, eps, rows, cols)
    upstream = [(left - right) * 2.0 for left, right in zip(pred, target)]
    _dx, dgamma, dbeta = layer_norm_backward_spec(values, gamma, eps, upstream, rows, cols)
    return (
        [value - lr * grad for value, grad in zip(gamma, dgamma)],
        [value - lr * grad for value, grad in zip(beta, dbeta)],
    )


def layer_norm_step_loop(
    values: list[float],
    gamma: list[float],
    beta: list[float],
    target: list[float],
    eps: float,
    lr: float,
    rows: int,
    cols: int,
) -> tuple[list[float], list[float]]:
    pred = layer_norm_loop(values, gamma, beta, eps, rows, cols)
    upstream = []
    i = 0
    while i < len(pred):
        upstream.append((pred[i] - target[i]) * 2.0)
        i += 1
    _dx, dgamma, dbeta = layer_norm_backward_loop(values, gamma, eps, upstream, rows, cols)
    new_gamma = []
    new_beta = []
    i = 0
    while i < len(gamma):
        new_gamma.append(gamma[i] - lr * dgamma[i])
        new_beta.append(beta[i] - lr * dbeta[i])
        i += 1
    return new_gamma, new_beta


def check_layer_norm() -> None:
    # mean 0, variance 1, eps 3, rstd 1/2. The normalized row is
    # [0.5, -0.5], then gamma and beta make [2, -1]. Every value is exact.
    values = [1.0, -1.0]
    gamma = [2.0, 4.0]
    beta = [1.0, 1.0]
    got = layer_norm_spec(values, gamma, beta, 3.0, 1, 2)
    if not same(got, [2.0, -1.0]):
        raise SystemExit(f"layer norm hand value is {got}")
    if not same(got, layer_norm_loop(values, gamma, beta, 3.0, 1, 2)):
        raise SystemExit("layer norm loop disagreed on the hand value")
    upstream = [4.0, -2.0]
    back = layer_norm_backward_spec(values, gamma, 3.0, upstream, 1, 2)
    expect = ([3.0, -3.0], [2.0, 1.0], [4.0, -2.0])
    if not triples_same(back, expect):
        raise SystemExit(f"layer norm backward is {back}")
    if not triples_same(back, layer_norm_backward_loop(values, gamma, 3.0, upstream, 1, 2)):
        raise SystemExit("layer norm backward loop disagreed on the hand value")
    stepped = layer_norm_step_spec(values, gamma, beta, [0.0, 0.0], 3.0, 0.5, 1, 2)
    if not same(stepped[0], [1.0, 3.5]) or not same(stepped[1], [-1.0, 2.0]):
        raise SystemExit(f"layer norm step is {stepped}")
    if stepped != layer_norm_step_loop(values, gamma, beta, [0.0, 0.0], 3.0, 0.5, 1, 2):
        raise SystemExit("layer norm step loop disagreed")
    # The update is the subtraction, not a second formula.
    pred = layer_norm_spec(values, gamma, beta, 3.0, 1, 2)
    loss_up = [(left - right) * 2.0 for left, right in zip(pred, [0.0, 0.0])]
    _dx, dgamma, dbeta = layer_norm_backward_spec(values, gamma, 3.0, loss_up, 1, 2)
    if stepped != (
        [2.0 - 0.5 * dgamma[0], 4.0 - 0.5 * dgamma[1]],
        [1.0 - 0.5 * dbeta[0], 1.0 - 0.5 * dbeta[1]],
    ):
        raise SystemExit("layer norm step is not value - lr * grad")

    empty = layer_norm_spec([], [1.0], [0.0], 1.0, 0, 1)
    if empty != [] or empty != layer_norm_loop([], [1.0], [0.0], 1.0, 0, 1):
        raise SystemExit("layer norm kept a row of an empty batch")
    empty_back = layer_norm_backward_spec([], [1.0, 2.0], 1.0, [], 0, 2)
    if not triples_same(empty_back, ([], [0.0, 0.0], [0.0, 0.0])):
        raise SystemExit(f"layer norm backward on no rows is {empty_back}")

    rng = random.Random(8)
    for _ in range(20):
        rows = rng.randrange(0, 5)
        cols = rng.randrange(1, 5)
        sample = [float(rng.randrange(-3, 4)) for _ in range(rows * cols)]
        weight = [float(rng.randrange(-2, 3)) for _ in range(cols)]
        shift = [float(rng.randrange(-2, 3)) for _ in range(cols)]
        grad = [float(rng.randrange(-2, 3)) for _ in range(rows * cols)]
        target = [float(rng.randrange(-2, 3)) for _ in range(rows * cols)]
        eps = 0.25 if rng.randrange(0, 2) == 0 else 1.0
        if not same(
            layer_norm_spec(sample, weight, shift, eps, rows, cols),
            layer_norm_loop(sample, weight, shift, eps, rows, cols),
        ):
            raise SystemExit("layer norm loop disagreed with the spec")
        if not triples_same(
            layer_norm_backward_spec(sample, weight, eps, grad, rows, cols),
            layer_norm_backward_loop(sample, weight, eps, grad, rows, cols),
        ):
            raise SystemExit("layer norm backward loop disagreed with the spec")
        if layer_norm_step_spec(sample, weight, shift, target, eps, 0.5, rows, cols) != (
            layer_norm_step_loop(sample, weight, shift, target, eps, 0.5, rows, cols)
        ):
            raise SystemExit("layer norm step loop disagreed with the spec")


def main() -> None:
    square_a = [1.0, 2.0, 3.0, 4.0]
    square_b = [5.0, 6.0, 7.0, 8.0]
    check_case(2, 2, 2, square_a, square_b)
    got = matmul_scalar(square_a, square_b, 2, 2, 2)
    expect = [19.0, 22.0, 43.0, 50.0]
    if not same(got, expect):
        raise SystemExit(f"2x2 demo is {got}, expected {expect}")

    rect_a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    rect_b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    check_case(2, 3, 2, rect_a, rect_b)
    got = matmul_scalar(rect_a, rect_b, 2, 3, 2)
    expect = [58.0, 64.0, 139.0, 154.0]
    if not same(got, expect):
        raise SystemExit(f"2x3 demo is {got}, expected {expect}")

    check_case(0, 4, 3, [], [0.0] * 12)
    check_case(3, 4, 0, [0.0] * 12, [])
    check_case(2, 0, 5, [], [])
    check_case(1, 4, 1, [1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0])

    rng = random.Random(0)
    for _ in range(40):
        m = rng.randrange(0, 9)
        k = rng.randrange(0, 9)
        n = rng.randrange(0, 9)
        a_int = [rng.randrange(-1000, 1001) for _ in range(m * k)]
        b_int = [rng.randrange(-1000, 1001) for _ in range(k * n)]
        a = [float(x) for x in a_int]
        b = [float(x) for x in b_int]
        check_case(m, k, n, a, b)
        exact = [float(x) for x in matmul_int(a_int, b_int, m, k, n)]
        if not same(matmul_scalar(a, b, m, k, n), exact):
            raise SystemExit("small integers left binary64")

    # 2^53 + 1 is not a binary64 number. The spec still describes the
    # rounded dot; it does not describe the integer dot. The kernel's
    # contract is the rounded one.
    rounded = dot_wide([float(2**53), 1.0], [1.0, 1.0])
    if int(rounded) != 2**53:
        raise SystemExit(f"expected the float dot to round to 2^53, got {rounded}")
    if dot_scalar([float(2**53), 1.0], [1.0, 1.0]) != rounded:
        raise SystemExit("wide and scalar diverged on the inexact dot")

    # Three terms: a right fold adds the two 1s before the large value,
    # so it keeps the 2. A left fold, which is what the loops do, loses it.
    tall = [float(2**53), 1.0, 1.0]
    ones = [1.0, 1.0, 1.0]
    left = dot_scalar(tall, ones)
    spec_dot = dot_pair(1, len(tall), tall, ones)
    right = tall[0] * ones[0] + (tall[1] * ones[1] + tall[2] * ones[2])
    if not same([left], [spec_dot]) or not same([left], [dot_wide(tall, ones)]):
        raise SystemExit(f"left fold diverged: loop {left} spec {spec_dot}")
    if same([left], [right]):
        raise SystemExit("the association witness stopped distinguishing the folds")

    check_pointwise()
    check_line()
    check_layer()
    check_mlp()
    check_adam()
    check_adam_two()
    check_caller()
    check_layer_norm()

    print("spec, scalar, and four-wide agree")
    print("2x2", matmul_scalar(square_a, square_b, 2, 2, 2))
    print("2x3", matmul_scalar(rect_a, rect_b, 2, 3, 2))
    print("40 random integer matrices agreed with the integer product")
    print("at 2^53 the integer sum and the binary64 dot differ, and both kernels follow binary64")
    print("a three-term dot follows the left fold, and a right fold is a different value")
    print("relu, add, sub, mul, bias, sse, sgd, the line, the linear step, and the two-layer step agree with the spec")
    print("eight steps of the zero mlp end below the loss at the start")
    print("one adam step agrees with the spec, including two exact steps")
    print("adam two steps from the 2^200 bound end at 0.5 0.375 0.1875")
    print("caller scale-then-shift update is value - lr * grad and matches the spec")
    print("layer norm of [1, -1] is [2, -1], and one step is gamma [1, 3.5] beta [-1, 2]")
    print("shift activation accepts a product of two locals, including 2^81 and 2^160")


if __name__ == "__main__":
    try:
        main()
    except SystemExit as exc:
        if exc.code not in (None, 0):
            print(exc, file=sys.stderr)
        raise
