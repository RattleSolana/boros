#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare robust regression values, both gradients and repeated training on CPU."""

from warnings import catch_warnings, simplefilter

import torch
from torch.nn import functional as F
from graph_torch import Compare, b

CASES = (
    ("L1Loss", "l1_loss", {}),
    ("SmoothL1Loss", "smooth_l1_loss", {"beta": 0.}),
    ("SmoothL1Loss", "smooth_l1_loss", {"beta": .375}),
    ("SmoothL1Loss", "smooth_l1_loss", {"beta": 2.7}),
    ("HuberLoss", "huber_loss", {"delta": .375}),
    ("HuberLoss", "huber_loss", {"delta": 2.7}),
)


def case(compare, module, name, options, reduction, source, target, *, functional, track=(True, True)):
    where = (name, options, reduction, source.shape, target.shape, functional, track)
    x, y = (t.clone().requires_grad_(flag) for t, flag in zip((source, target), track, strict=True))
    a, c = (b.tensor(t.tolist(), requires_grad=t.requires_grad) for t in (x, y))
    # Both APIs warn on shape mismatch. The native checks assert this separately.
    with catch_warnings():
        if x.shape != y.shape:
            simplefilter("ignore", UserWarning)
        if functional:
            actual = getattr(b.nn.functional, name)(a, c, reduction=reduction, **options)
            expected = getattr(F, name)(x, y, reduction=reduction, **options)
        else:
            actual = getattr(b.nn, module)(reduction=reduction, **options)(a, c)
            expected = getattr(torch.nn, module)(reduction=reduction, **options)(x, y)
    compare(actual, expected, where)
    seed = torch.randn_like(expected)
    actual.backward(b.tensor(seed.tolist()))
    expected.backward(seed)
    compare(a.grad, x.grad, (where, "input"))
    compare(c.grad, y.grad, (where, "target"))


def train(compare, module, options):
    start = [-2.75, -.5, -.375, -.125, 0., .125, .375, .5, 2.75]
    x = torch.tensor(start, requires_grad=True)
    y = torch.zeros_like(x, requires_grad=True)
    a = b.nn.Parameter(start)
    c = b.nn.Parameter([0.]*len(start))
    settings = {"lr": .1875, "momentum": .5}
    rule = torch.optim.SGD([x, y], foreach=False, **settings)
    opt = b.optim.SGD([a, c], **settings)
    loss = getattr(b.nn, module)(reduction="sum", **options)
    ref = getattr(torch.nn, module)(reduction="sum", **options)
    run = opt.run(loss(a, c), repeat=15)
    assert run.verify()
    losses = []
    for _ in run.losses:
        rule.zero_grad()
        result = ref(x, y)
        losses.append(result.detach())
        result.backward()
        rule.step()
    compare(b.tensor(run.losses), torch.stack(losses), (module, options, "loss trajectory"))
    for u, v in ((a, x), (c, y)):
        compare(u, v, (module, options, "updated leaf"))
        compare(opt.state[u]["momentum_buffer"], rule.state[v]["momentum_buffer"],
                (module, options, "momentum"))
    return len(run.losses)


def main():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(191)
    compare = Compare()
    cases = steps = 0
    with b.session():
        for module, name, options in CASES:
            edge = options.get("beta", options.get("delta", 1.))
            values = torch.tensor([-4., -edge, -.125, -0., 0., .125, edge, 4.])
            for reduction in ("none", "sum", "mean"):
                for i, (x, y, track) in enumerate((
                    (values, torch.zeros_like(values), (True, True)),
                    (torch.randn(()), torch.randn(()), (True, False)),
                    (torch.randn(4, 5), torch.randn(4, 5), (False, True)),
                    (torch.randn(2, 1, 3), torch.randn(1, 4, 1), (True, True)),
                    (torch.randn(2, 1, 1, 2, 1, 1, 2, 1), torch.randn(()), (True, True)),
                )):
                    case(compare, module, name, options, reduction, x, y,
                         functional=i%2 == 0, track=track)
                    cases += 1
            # Span the native first-maximum row tile boundary.
            case(compare, module, name, options, "none", torch.randn(65, 67),
                 torch.randn(65, 67), functional=False)
            cases += 1
            steps += train(compare, module, options)
    print(f"PyTorch {torch.__version__}, {cases} robust loss cases, {steps} SGD steps, "
          f"{compare.values:,} values, max absolute error {compare.peak:.6g}")


if __name__ == "__main__":
    main()
