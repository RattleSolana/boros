#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU float64 differential for reduction values, first-order VJPs and replay."""

import torch
from graph_torch import Compare, b


def case(compare, name, data, dim, keepdim, *, functional, correction=None):
    x = data.clone().requires_grad_()
    p = b.nn.Parameter(data.tolist())
    options = {"dim": dim, "keepdim": keepdim}
    if correction is not None:
        options["correction"] = correction
    label = name, tuple(x.shape), options
    actual = (getattr(b, name)(p, **options) if functional else getattr(p, name)(**options))
    if name == "min" and dim is None:
        expected = x.min().reshape((1,)*x.ndim if keepdim else ())
    else:
        expected = getattr(torch, name)(x, **options)
    a = actual if isinstance(actual, tuple) else (actual,)
    e = expected if isinstance(expected, tuple) else (expected,)
    loss = reference = None
    for i, (value, want) in enumerate(zip(a, e, strict=True)):
        assert value.requires_grad == want.requires_grad, (label, i)
        compare(value, want, (label, i))
        if want.requires_grad:
            seed = torch.randn_like(want)
            term, ref = (value*b.tensor(seed.tolist())).sum(), (want*seed).sum()
            loss = term if loss is None else loss+term
            reference = ref if reference is None else reference+ref
    if loss is not None:
        loss.backward()
        reference.backward()
        compare(p.grad, x.grad, (label, "gradient"))
    else:
        assert p.grad is None


def training(compare, name, fn, start, lr, steps):
    x = torch.tensor(start, requires_grad=True)
    p = b.nn.Parameter(start)
    rule = torch.optim.SGD([x], lr=lr, foreach=False)
    run = b.optim.SGD([p], lr=lr).run(fn(b, p), repeat=steps)
    assert run.verify()
    losses = []
    for _ in range(steps):
        rule.zero_grad()
        value = fn(torch, x)
        losses.append(value.detach())
        value.backward()
        rule.step()
    compare(b.tensor(run.losses), torch.stack(losses), (name, "trajectory"))
    compare(p, x, (name, "updated parameters"))
    return steps


def main():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(617)
    compare = Compare()
    cases = steps = 0
    with b.session():
        for x, dims in (
                (torch.tensor(-0.), (None, -1, 0)),
                (torch.tensor([2., 1., 1., 2.]), (None, -1)),
                (torch.tensor([[-0., 0., 0.], [1., 1., -2.]]), (None, 0, -1, (1, 0))),
                (torch.full((2, 7), .1), (None, -1, (0, 1))),
                (torch.randn(2, 3, 4), (None, 0, 1, -1, (0, -1), (-1, 0), [2, 1])),
                (torch.randint(-2, 3, (3, 4, 5)).double(), (None, 1, (-1, 0))),
                (torch.randn(2, 1, 2, 1, 1, 2, 2, 1), (None, 1, (-2, 0, 5)))):
            for dim in dims:
                axes = tuple(range(x.ndim)) if dim is None else (dim,) if type(dim) is int else dim
                size = 1
                for axis in axes:
                    size *= x.shape[axis] if x.ndim else 1
                for keep in (False, True):
                    for op in ("min", "argmin", "amax", "amin", "logsumexp"):
                        if op in ("min", "argmin") and isinstance(dim, (tuple, list)):
                            continue
                        if op == "logsumexp" and dim is None:
                            continue
                        case(compare, op, x, dim, keep, functional=keep)
                        cases += 1
                    for correction in range(min(size, 3)):
                        for op in ("std", "std_mean", "var_mean"):
                            case(compare, op, x, dim, keep, functional=keep, correction=correction)
                            cases += 1
        # First minima across the 4,096-row split and severe exponential shifts.
        x = torch.randn(65, 67, 2)
        for op, dim in (("min", -1), ("argmin", None), ("amin", -1), ("amax", (2, 0))):
            case(compare, op, x, dim, False, functional=False)
            cases += 1
        x = torch.tensor([[1000., 999., -1000.], [-1000., -1000., -1000.]])
        case(compare, "logsumexp", x, -1, True, functional=True)
        cases += 1
        steps += training(compare, "switch", lambda lib, t: t.amax()-t.amin()+t.argmin(),
                          [.5, -.5], 1., 8)
        steps += training(compare, "ties", lambda lib, t: lib.amax(t), [1., 0., 0.], 1., 8)
        steps += training(compare, "std", lambda lib, t: t.std(correction=0), [.5, -.5], 1., 4)
        steps += training(compare, "var", lambda lib, t: lib.var_mean(t, correction=0)[0],
                          [.5, -.5], 1., 4)
        steps += training(compare, "logsumexp", lambda lib, t: lib.logsumexp(t, 0),
                          [.25, -.25], 6., 10)
    print(f"PyTorch {torch.__version__}, {cases} reductions, {steps} SGD steps, "
          f"{compare.values:,} values, max absolute error {compare.peak:.6g}")


if __name__ == "__main__":
    main()
