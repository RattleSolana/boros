#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise the checked graph independently of Python's tensor implementation."""

from argparse import ArgumentParser
from itertools import chain
import math
import os
from pathlib import Path
import struct
import subprocess


def pack(fmt, *values):
    return struct.pack("<" + fmt, *values)


def numbers(items):
    return pack(f"{len(items)}d", *items)


def frame(op, flags, shape, a=0, b=None):
    return pack("BB4H", op, flags, a, a if b is None else b, *shape)


def leaf(x, shape, flags=2):
    return frame(0, flags, shape) + numbers(x)


def graph(*frames, seed=None):
    raw = pack("4sHBB", b"GRF1", len(frames), int(seed is not None), 0)
    return raw + b"".join(frames) + (b"" if seed is None else numbers(seed))


def check(binary):
    count = failed = 0

    def run(raw, rejected=False):
        nonlocal count, failed
        p = subprocess.run([binary], input=raw, capture_output=True, timeout=20)
        if p.returncode != int(rejected) or p.stderr or (rejected and p.stdout):
            raise AssertionError((raw[:48], len(raw), p.returncode, p.stderr[:200], p.stdout[:40]))
        count += 1
        failed += rejected
        return p.stdout

    # Compare values with an independent formula. Differentiate the formula,
    # never the binary, around non-singular points away from ReLU kinks.
    x = [-1.4, 0.3, 1.25, -0.65, 0.125, 0.92]
    y = [0.31, -1.75, 0.56, -0.5, 2.0, -0.9]

    def softmax(v, log=False):
        result = []
        for i in range(0, len(v), 3):
            row = v[i:i+3]
            shift = max(row)
            logs = [a - shift - math.log(sum(math.exp(b - shift) for b in row)) for a in row]
            result.extend(logs if log else map(math.exp, logs))
        return result

    functions = {
        1: lambda v: [a+b for a, b in zip(v[:6], v[6:], strict=True)],
        2: lambda v: [a-b for a, b in zip(v[:6], v[6:], strict=True)],
        3: lambda v: [a*b for a, b in zip(v[:6], v[6:], strict=True)],
        4: lambda v: [sum(v[i*3+k] * v[6+k*2+j] for k in range(3))
                      for i in range(2) for j in range(2)],
        5: lambda v: [a/b for a, b in zip(v[:6], v[6:], strict=True)],
        6: lambda v: [max(0, a) for a in v],
        7: lambda v: [v[i*3+j] for j in range(3) for i in range(2)],
        8: lambda v: v,
        9: lambda v: [sum(v)],
        10: lambda v: v * 4,
        11: lambda v: [v[j]+v[3+j] for j in range(3)],
        12: softmax,
        13: lambda v: softmax(v, True),
        14: lambda v: list(map(math.exp, v)),
        15: lambda v: list(map(math.log, v)),
        16: lambda v: list(map(math.sqrt, v)),
        17: lambda v: list(map(math.tanh, v)),
        18: lambda v: [1/(1+math.exp(-a)) for a in v],
        19: lambda v: [-a for a in v],
        25: lambda v: [sum(v[i*3+k] * v[6+i*3+k] for k in range(3)) for i in range(2)],
    }
    shape = (2, 3)
    shapes = {4: (2, 2), 7: (3, 2), 8: (3, 2), 9: (1, 1), 10: (4, 3), 11: (1, 3), 25: (2, 1)}
    errors = []
    for op, f in functions.items():
        values = list(map(abs, x)) if op in (15, 16) else x.copy()
        if op == 10:
            values = values[:3]
        nodes = [leaf(values, (1, 3) if op == 10 else shape)]
        if op <= 5 or op == 25:
            rhs = {4: (3, 2), 25: (6, 1)}.get(op, shape)
            nodes.append(leaf(y, rhs))
            values.extend(y)
        nodes.append(frame(op, 1, shapes.get(op, shape), 0, len(nodes)-1))
        expected = f(values)
        seed = [0.137*i - 0.35 for i in range(len(expected))]
        raw = graph(*nodes, seed=seed)
        out = run(raw)
        assert out == run(raw)
        n = len(values)
        terms = struct.unpack(f"<{n + len(seed)}d", out)
        for a, b in zip(terms[n:], expected, strict=True):
            assert math.isclose(a, b, abs_tol=1e-14, rel_tol=1e-14), (op, a, b)
        for i, grad in enumerate(terms[:n]):
            h = 1e-6
            up, down = values.copy(), values.copy()
            up[i] += h
            down[i] -= h
            fd = math.fsum(g*(a-b) for g, a, b in zip(seed, f(up), f(down), strict=True)) / (2*h)
            errors.append(abs(grad - fd))
            assert math.isclose(grad, fd, abs_tol=3e-9, rel_tol=3e-9), (op, i, grad, fd)

    # Exercise full 16-column panels, every tail width and an odd last
    # row on both planes. Each scalar product rounds before its addition.
    def check_panels():
        m, k, n = 97, 128, 111

        def matrix(rows, cols, offset):
            return [[((97*i + 131*j + offset) % 257 - 128.5) / 257
                     for j in range(cols)] for i in range(rows)]

        def product(a, b):
            cols = list(zip(*b, strict=True))
            for row in a:
                for col in cols:
                    acc = 0.0
                    for left, right in zip(row, col, strict=True):
                        acc = acc + left * right
                    yield acc

        a, b, g, dx, dy, value = [], [], [], [], [], []
        for plane in range(2):
            left = matrix(m, k, plane)
            right = matrix(k, n, plane + 7)
            seed = matrix(m, n, plane + 19)
            left[0][:3] = [2.0**54, 1.0, -(2.0**54)]
            left[1][:3] = [-1.0, 1.0 + 2.0**-27, 0.0]
            for i in range(3):
                right[i] = [1.0] * n
            right[1][1] = 1.0 - 2.0**-27
            a.extend(chain.from_iterable(left))
            b.extend(chain.from_iterable(right))
            g.extend(chain.from_iterable(seed))
            dx.extend(product(seed, zip(*right, strict=True)))
            dy.extend(product(zip(*left, strict=True), seed))
            value.extend(product(left, right))
        raw = graph(leaf(a, (2*m, k)), leaf(b, (2*k, n)), frame(25, 1, (2*m, n), 0, 1), seed=g)
        assert run(raw) == numbers(dx + dy + value)

        # X.T @ G may compact logical rows directly from strided columns.
        # Exercise mixed density, empty columns, signed zero, a subnormal
        # and both sides of the fast path's alignment and size conditions.
        for m, k, n in ((32, 33, 64), (33, 32, 96), (31, 32, 64), (32, 33, 65),
                        (17, 37, 128), (128, 31, 64), (16, 32, 128)):
            left, right, seed = matrix(m, k, 1), matrix(k, n, 7), matrix(m, n, 19)
            for i, row in enumerate(left):
                row[0] = 0. if i % 2 else -0.
                for j in range(1, k):
                    if i == 0 or (j % 2 and i % 5):
                        row[j] = -0. if (i+j) % 2 else 0.
            left[0][1] = math.ulp(0.)
            left[1][1] = 2.0**54
            left[5][1] = 1.0
            left[10][1] = -(2.0**54)
            for i in (1, 5, 10):
                seed[i][0] = 1.0
            dx = product(seed, zip(*right, strict=True))
            dy = product(zip(*left, strict=True), seed)
            value = product(left, right)
            raw = graph(leaf(list(chain.from_iterable(left)), (m, k)),
                        leaf(list(chain.from_iterable(right)), (k, n)),
                        frame(4, 1, (m, n), 0, 1), seed=list(chain.from_iterable(seed)))
            assert run(raw) == numbers(list(chain(dx, dy, value)))

    check_panels()

    # Two 2 by 3 planes times two 3 by 2 planes. Neither values nor
    # cotangents can read across a batch boundary.
    lhs = leaf(list(range(1, 13)), (4, 3))
    rhs = leaf(list(range(1, 13)), (6, 2))
    bmm = frame(25, 1, (4, 2), 0, 1)
    expected = [3, 7, 11]*2 + [15, 19, 23]*2
    expected += [5, 5, 7, 7, 9, 9, 17, 17, 19, 19, 21, 21]
    expected += [22, 28, 49, 64, 220, 244, 301, 334]
    assert run(graph(lhs, rhs, bmm, seed=[1]*8)) == numbers(expected)
    run(graph(lhs, leaf([1]*10, (5, 2)), bmm, seed=[1]*8), True)
    run(graph(leaf([1]*9, (3, 3)), rhs, bmm, seed=[1]*8), True)
    run(graph(lhs, rhs, frame(25, 1, (2, 4), 0, 1), seed=[1]*8), True)
    # Window and spread describe an affine row selection with two words.
    # Compare their values and pullbacks with explicit maps, including
    # overlapping rows, signed zero and order-sensitive cancellation.
    for base, stride in ((0, 0), (1, 1), (2, 3), (0, 4)):
        indices = [base + i*stride+j for i in range(3) for j in range(3)]
        raw = pack("II", base, stride)
        explicit = pack("9I", *indices)
        short = [2**53, -0., 1., 1., -1., -1., -(2**53), 1., 5e-324]
        long = [1., -0., 0., 2., 3., -1., 4., 5., 6., 7., 8., 9.]
        for op, x0, target, seed in ((28, long, (3, 3), short), (29, short, (4, 3), long)):
            src = leaf(x0, (len(x0)//3, 3))
            packet = graph(src, frame(op, 1, target)+raw, seed=seed)
            expected = graph(src, frame(op-8, 1, target)+explicit, seed=seed)
            assert run(packet) == run(expected)
            for invalid in (raw[:-1], raw+b"!", pack("II", 10, 0),
                            pack("II", 4, 3), pack("II", 0, 0xffffffff), pack("II", 0xffffffff, 1)):
                run(graph(src, frame(op, 1, target)+invalid, seed=seed), True)
            run(graph(src, src, frame(op, 1, target, 0, 1)+raw, seed=seed), True)
            run(graph(src, frame(op, 1, target, 1)+raw, seed=seed), True)
    # A huge hidden peak, an empty mask and a tied visible peak.
    scores = leaf([9999, -1000, -1000, 1, 2, 3, 10, -8, 10], (3, 3))
    visible = [0, 1, 1, 0, 0, 0, 1, 0, 1]
    mask = leaf(visible, (3, 3), 0)
    masked = frame(26, 1, (3, 3), 0, 1)
    data = graph(scores, mask, masked, seed=list(range(9)))
    out = struct.unpack("<18d", run(data))
    assert out == (0, -.25, .25, 0, 0, 0, -.5, 0, .5, 0, .5, .5, 0, 0, 0, .5, 0, .5)
    run(graph(scores, leaf(visible, (3, 3)), masked, seed=list(range(9))), True)
    run(graph(scores, leaf(visible, (1, 9), 0), masked, seed=list(range(9))), True)
    # Comparisons observe the current values, including both signs of zero.
    # A gate must select its branch without changing that branch's zero sign.
    s6 = (1, 6)
    values = [-0.0, 0.0, 1, -1, 5e-324, -5e-324]
    zeros = leaf([0.0] * 6, s6, 0)
    flags = [0.0, 0.0, 0.0, 1, 0.0, 1]
    less = frame(30, 1, s6, 0, 1)
    same = frame(31, 1, s6, 0, 1)
    assert run(graph(leaf(values, s6, 0), zeros, less)) == numbers(flags)
    assert run(graph(leaf(values, s6, 0), zeros, same)) == numbers([1, 1, 0, 0, 0, 0])
    cot = [-0.0, 0.0, 2, -2, 3, -3]
    selected = frame(32, 1, s6, 0, 2)
    assert run(graph(leaf(values, s6), zeros, less, selected, seed=cot)) == numbers(
        [0, 0, 0, -2, 0, -3] + flags + [-0.0, -0.0, -0.0, -1, -0.0, -5e-324])
    assert run(graph(leaf(values, s6), zeros, same, selected, seed=cot)) == numbers(
        [-0.0, 0.0, 0, 0, 0, 0] + [1, 1, 0, 0, 0, 0] + values[:2] + [-0.0] * 4)
    # A condition alone is no path to a requested gradient.
    run(graph(leaf(values, s6), leaf([0] * 6, s6), less, selected, seed=cot), True)
    for op in (30, 31):
        run(graph(zeros, zeros, frame(op, 2, s6, 0, 1), seed=cot), True)
    for op in (30, 31, 32, 33):
        run(graph(zeros, leaf(values, (3, 2), 0), frame(op, 1, s6, 0, 1)), True)
    for bad in (-1.0, 0.5, 1.0 + 2**-52, 5e-324):
        run(graph(zeros, leaf([bad] * 6, s6, 0), frame(32, 1, s6, 0, 1)), True)
    run(graph(zeros, zeros, frame(33, 1, s6, 0, 1)), True)
    run(graph(zeros, leaf(flags, s6), frame(32, 1, s6, 0, 1), seed=cot), True)
    # Column broadcast and its transpose preserve flat layouts. The first
    # example distinguishes ordered accumulation from pairwise summation.
    lines = (2, 4)
    top = [2**53, 1., -2**53, 3.]
    low = [-0., -3., 2., 5.]
    assert run(graph(leaf([-0., 2.], (1, 2)), frame(34, 1, lines),
                     seed=top + low)) == numbers([3, 4] + [-0.] * 4 + [2.] * 4)
    assert run(graph(leaf(top + low, lines), frame(35, 1, (1, 2)),
                     seed=[-0., -5.])) == numbers([-0.] * 4 + [-5.] * 4 + [3., 4.])
    assert run(graph(leaf([-0.], (1, 1)), frame(36, 1, lines),
                     seed=top + low)) == numbers([7.] + [-0.] * 8)
    for op in (34, 35, 36):
        run(graph(leaf(top + low, lines, 0), frame(op, 1, (1, 3))), True)
        run(graph(zeros, zeros, frame(op, 1, (1, 1), 0, 1)), True)
    # A repeated operand, two branches, a disconnected constant and an
    # intermediate cotangent all coexist. The last node is x*x + x.
    s = (1, 1)
    a = leaf([3], s, 3)
    b = frame(3, 3, s)
    shared = graph(a, b, leaf([4], s, 1), frame(1, 1, s, 1, 0), seed=[-2])
    assert run(shared) == numbers([3, -14, 9, -2, 4, 12])
    # x * stop(x) uses x twice in the primal and once in the pullback.
    stop = frame(27, 1, s)
    assert run(graph(a, stop, frame(3, 1, s, 0, 1), seed=[-2])) == numbers([3, -6, 3, 9])
    assert run(graph(leaf([-0.0], s, 0), stop)) == numbers([-0.0])
    run(graph(a, stop, seed=[1]), True)
    run(graph(a, frame(27, 2, s), seed=[1]), True)
    run(graph(leaf([1, 2], (1, 2), 0), frame(27, 1, (2, 1))), True)
    run(graph(a, a, frame(27, 1, s, 0, 1)), True)
    assert run(graph(leaf([-0.0], s, 1))) == numbers([-0.0])
    assert run(graph(leaf([3], s, 2), seed=[-0.0])) == numbers([-0.0])
    # Every selected VJP, even zero, must have a path to the target.
    assert run(graph(a, frame(2, 1, s), seed=[1])) == numbers([3, 0, 0])
    assert run(graph(a, frame(5, 1, s), seed=[1])) == numbers([3, 0, 1])
    assert run(graph(leaf([1.0], s, 0), *(frame(19, int(i == 4094), s, i)
                                          for i in range(4095)))) == numbers([-1.0])
    for op, expected in ((12, [1, 0]), (13, [0, -2000]), (18, [1, 0])):
        assert run(graph(leaf([1000, -1000], (1, 2), 0), frame(op, 1, (1, 2)))) == numbers(expected)

    # Repeated indices accumulate in source order, and the padding marker
    # represents a literal zero with no edge to the input.
    route = frame(20, 1, (1, 5)) + pack("5I", 2, 1, 2, 0xffffffff, 2)
    x3 = leaf([3, -2, 5], (1, 3))
    picked = graph(x3, route, seed=[1, 2, 4, 8, 16])
    assert run(picked) == numbers([0, 2, 21, 5, -2, 5, 0, 5])
    reverse = frame(21, 1, (1, 3)) + pack("5I", 2, 1, 2, 0xffffffff, 2)
    combined = graph(leaf([1, 2, 4, 8, 16], (1, 5)), reverse, seed=[3, -2, 5])
    assert run(combined) == numbers([5, -2, 5, 0, 5, 0, 2, 21])
    ordered = frame(21, 1, (1, 1)) + bytes(12)
    assert run(graph(leaf([2.0**54, 1, -2.0**54], (1, 3), 0), ordered)) == numbers([0])
    assert run(graph(leaf([2.0**54, -2.0**54, 1], (1, 3), 0), ordered)) == numbers([1])
    for op in (20, 21):
        for bad in (1, 2, 0xfffffffe):
            run(graph(leaf([1], s, 0), frame(op, 1, s) + pack("I", bad)), True)
        run(graph(leaf([1], s, 0), frame(op, 1, s) + bytes(3)), True)

    scores = [1, 5, 5, -4, -4, -5]
    arg = graph(leaf(scores, (2, 3), 0), frame(24, 1, (2, 1)))
    assert run(arg) == numbers([1, 0])
    winners = graph(leaf(scores, (2, 3)), frame(23, 1, (2, 1)), seed=[-7, 2])
    assert run(winners) == numbers([0, -7, 0, 2, 0, 0, 5, -4])
    run(graph(leaf(scores, (2, 3), 0), frame(24, 2, (2, 1)), seed=[1, 2]), True)
    joined = graph(leaf([2, 3], (1, 2)), leaf([4, 5], (2, 1)),
                   frame(22, 1, (2, 2), 0, 1), seed=[1, 0, -1, 4])
    assert run(joined) == numbers([1, 0, -1, 4, 2, 3, 4, 5])
    run(graph(leaf([1], s, 0), frame(22, 1, s)), True)

    # Explicit optimizer arithmetic with independent per-parameter corrections.
    def update(grad, c1, c2):
        return pack("HH12d", 1, 1, .25, 1, .5, .75, .5, 0, c1, c2, 0, 0, 0, grad)

    opt = pack("4sHBB", b"OPT1", 2, 2, 0) + update(-.5, .5, .25) + update(.5, 1, .25)
    assert run(opt) == numbers([.125, -.25, .0625, -.0625, .25, .0625])
    for raw in (shared, opt, picked, combined):
        for end in range(len(raw)):
            run(raw[:end], True)
        for tail in (b"\0", raw, b"x"):
            run(raw+tail, True)
        for i, replacement in ((0, b"?"), (1, b"?"), (4, bytes(2)), (6, b"\xff"), (7, b"\x01")):
            run(raw[:i]+replacement+raw[i+len(replacement):], True)
    for offset, v in ((12, -1), (20, 0), (28, 1), (36, 1), (44, 0), (52, -1),
                      (60, 0), (68, 2), (76, math.nan), (84, math.inf), (92, -1), (100, math.inf)):
        run(opt[:offset] + pack("d", v) + opt[offset+8:], True)
    for raw in chain((
            graph(), graph(a), graph(a, a, seed=[1]), graph(a, b, seed=[]),
            graph(frame(0, 1, s, 1)+numbers([0])), graph(frame(0, 1, (0, 0))),
            graph(frame(0, 1, (4097, 1))), graph(frame(19, 1, s)),
            graph(a, b, frame(6, 1, s, 0, 1), seed=[1]),
            graph(leaf([0], s), frame(5, 1, s), seed=[1]),
            graph(leaf([-1], s), frame(16, 1, s), seed=[1]),
            graph(leaf([-1], s), frame(15, 1, s), seed=[1]),
            graph(leaf([3], s, 4), seed=[1]),
            graph(a, frame(3, 1, s, 0, 1), seed=[1]),
            graph(a, frame(3, 1, (2, 1)), seed=[1]),
            graph(a, frame(8, 1, (1, 2)), seed=[1, 1]),
            graph(a, frame(255, 1, s), seed=[1]),
            graph(a, frame(1, 1, s), seed=[math.nan]),
            graph(leaf([math.inf], s, 1)),
    ), (graph(leaf([1], s, 0), frame(op, 1, (1, 2))) for op in range(1, 20) if op != 8)):
        run(raw, True)

    # Close one end of each transfer, forcing the status-2 I/O paths.
    for fd in (0, 1):
        p = subprocess.run([binary], input=shared, preexec_fn=lambda stream=fd: os.close(stream),
                           capture_output=True, timeout=10)
        assert p.returncode == 2 and not p.stdout and not p.stderr
    print(f"{len(functions)} operations, {len(errors)} finite differences, max |error| {max(errors):.6g}")
    print(f"{count-failed} valid graph and optimizer requests, {failed} rejected and both I/O paths")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, nargs="?", default=Path("bazel-bin/examples/graph/graph"))
    check(parser.parse_args().binary)
