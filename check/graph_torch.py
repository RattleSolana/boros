#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Differential check of custom modules, graphs and optimizer state on CPU."""

import math
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import boros as b
from boros.nn import functional as BF


class Compare:
    def __init__(self):
        self.values = 0
        self.peak = 0.0

    def __call__(self, actual, expected, where="tensor", *, tol=2e-11):
        if actual is None or expected is None:
            assert actual is expected, where
            return
        a = torch.tensor(actual.tolist(), dtype=torch.float64)
        e = expected.detach().to(torch.float64)
        assert a.shape == e.shape, (a.shape, e.shape, where)
        error = (a-e).abs().max().item()
        assert math.isfinite(error), where
        self.peak = max(self.peak, error)
        self.values += e.numel()
        torch.testing.assert_close(a, e, rtol=tol, atol=tol, msg=lambda m: f"{where}\n{m}")


def primitives(compare):
    # Values, non-unit seeds and every active cotangent on the same inputs.
    pairs = (
        ((3, 5), (5,)), ((1, 5), (3, 1)), ((3, 1), (5,)), ((), (3, 2)),
        ((1,), (4,)), ((2, 1), (2, 1)), ((), ()), ((1, 1), ()),
    )
    for a, c in pairs:
        x = torch.randn(a, requires_grad=True)
        y = torch.randn(c, requires_grad=True)
        bx = b.tensor(x.detach().tolist(), requires_grad=True)
        by = b.tensor(y.detach().tolist(), requires_grad=True)

        def fn(u, v):
            p = (u + v).sigmoid() * (v - u).tanh()
            q = (u.square()+.1).log() / (1 + (1 + v.square()).sqrt())
            return (p-q).exp() + u * v - (2 / (1+v.square()))

        z, bz = fn(x, y), fn(bx, by)
        seed = torch.randn_like(z)
        z.backward(seed)
        bz.backward(b.tensor(seed.tolist()))
        for actual, expected in [(bz, z), (bx.grad, x.grad), (by.grad, y.grad)]:
            compare(actual, expected, (a, c))

    for a, c in (((7,), (7,)), ((7,), (7, 4)), ((6, 7), (7,)), ((3, 17), (17, 7))):
        x = torch.randn(a, requires_grad=True)
        y = torch.randn(c, requires_grad=True)
        bx = b.tensor(x.detach().tolist(), requires_grad=True)
        by = b.tensor(y.detach().tolist(), requires_grad=True)
        z, bz = x @ y, bx @ by
        seed = torch.randn_like(z)
        g = torch.autograd.grad(z, (x, y), seed)
        bg = b.autograd.grad(bz, (bx, by), seed.tolist())
        compare(bz, z)
        compare(bg[0], g[0])
        compare(bg[1], g[1])
        assert bx.grad is by.grad is None

    for axis in (-2, -1, 0, 1):
        for keep in (True, False):
            x = torch.randn(9, 11, requires_grad=True)
            bx = b.tensor(x.detach().tolist(), requires_grad=True)

            def reduced(t, axis=axis, keep=keep):
                z = t.transpose(0, 1) + t.T * 0.137
                return (z.softmax(axis) * z.log_softmax(axis)).sum(axis, keep) + z.mean(axis, keep)

            z, bz = reduced(x), reduced(bx)
            z.sum().backward()
            bz.sum().backward()
            compare(bz, z)
            compare(bx.grad, x.grad)
            compare(bx.argmax(axis, keep), x.argmax(axis, keep))

    for reduction in ("none", "mean", "sum"):
        for soft in (True, False):
            for shape in ((4,), (7, 4)):
                x = torch.randn(shape, requires_grad=True)
                y = torch.randn(shape).softmax(-1) if soft else torch.randint(0, 4, shape[:-1])
                bx = b.tensor(x.detach().tolist(), requires_grad=True)
                bz = BF.cross_entropy(bx, y.tolist(), reduction=reduction, label_smoothing=.13)
                z = F.cross_entropy(x, y, reduction=reduction, label_smoothing=.13)
                z.sum().backward()
                bz.sum().backward()
                compare(bz, z)
                compare(bx.grad, x.grad)
        x = torch.tensor([-1024., -3., -.05, 0., .05, 3., 1024.], requires_grad=True)
        y = torch.tensor([1., 0., .2, 1., .7, 1., 0.])
        bx = b.tensor(x.detach().tolist(), requires_grad=True)
        for bf, tf in ((BF.binary_cross_entropy_with_logits, F.binary_cross_entropy_with_logits),
                       (BF.mse_loss, F.mse_loss)):
            z = tf(x, y, reduction=reduction)
            bz = bf(bx, y.tolist(), reduction=reduction)
            z.sum().backward()
            bz.sum().backward()
            compare(bz, z)
            compare(bx.grad, x.grad)


def residual(nn):
    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Linear(13, 23)
            self.norm = nn.LayerNorm(23)
            self.shared = nn.Linear(23, 23)
            self.act = nn.GELU(approximate="tanh")
            self.out = nn.Linear(23, 5)
            self.extra = nn.Linear(23, 5, bias=False)

        def forward(self, x, extra):
            z = self.norm(self.stem(x))
            h = self.act(self.shared(z))
            y = self.out(self.shared(h) + z)
            if extra:
                y = y + self.extra(h)
            return y

    return Residual()


def train(compare, optimizer, kwargs):
    model = residual(b.nn)
    reference = residual(torch.nn)
    reference.load_state_dict({k: torch.tensor(v.tolist()) for k, v in model.state_dict().items()})
    opt = getattr(b.optim, optimizer)(model.parameters(), **kwargs)
    rule = getattr(torch.optim, optimizer)(reference.parameters(), **kwargs, foreach=False)
    snapshots = None
    for step in range(12):
        x = torch.randn((11 + step % 4, 13), requires_grad=True)
        y = torch.randint(0, 5, (len(x),))
        bx = b.tensor(x.detach().tolist(), requires_grad=True)
        if step == 6:
            snapshots = model.state_dict(), opt.state_dict()
        if step == 8:
            opt.param_groups[0]["lr"] *= .4
            rule.param_groups[0]["lr"] *= .4
        opt.zero_grad()
        rule.zero_grad()
        extra = step % 3 == 1
        pred = reference(x, extra)
        loss = F.cross_entropy(pred, y)
        bpred = model(bx, extra)
        bpred.retain_grad()
        pred.retain_grad()
        bloss = BF.cross_entropy(bpred, y.tolist())
        loss.backward()
        bloss.backward()
        compare(bpred, pred, (optimizer, step, "prediction"))
        compare(bloss, loss, (optimizer, step, "loss"))
        compare(bpred.grad, pred.grad, "intermediate")
        compare(bx.grad, x.grad, "input")
        for name, p in model.named_parameters():
            compare(p.grad, reference.get_parameter(name).grad, (optimizer, step, name, "grad"))
        rule.step()
        opt.step()
        state = opt.state
        for name, p in model.named_parameters():
            rp = reference.get_parameter(name)
            compare(p, rp, (optimizer, step, name))
            for key, value in rule.state[rp].items():
                if key == "step":
                    assert state[p][key] == int(value)
                else:
                    compare(state[p][key], value, (optimizer, step, name, key))
        if step == 6:
            # Resume a second instance with the exact moments and step counts,
            # including the branch skipped on most updates.
            clone = residual(b.nn)
            clone.load_state_dict(snapshots[0])
            again = getattr(b.optim, optimizer)(clone.parameters(), **kwargs)
            again.load_state_dict(snapshots[1])
            BF.cross_entropy(clone(bx.detach(), extra), y.tolist()).backward()
            again.step()
            for (name, p), (key, q) in zip(model.named_parameters(), clone.named_parameters(), strict=True):
                assert name == key and p._node.read() == q._node.read()
                assert opt._states[p] == again._states[q]
    return 12


def closed(compare, optimizer, kwargs):
    model = residual(b.nn)
    reference = residual(torch.nn)
    reference.load_state_dict({k: torch.tensor(v.tolist()) for k, v in model.state_dict().items()})
    opt = getattr(b.optim, optimizer)(model.parameters(), **kwargs)
    rule = getattr(torch.optim, optimizer)(reference.parameters(), **kwargs, foreach=False)
    steps = 0
    for count, extra in ((4, False), (7, True), (2, False), (5, True)):
        # Skip the optional branch for entire runs. Its own clock and Adam
        # correction factors must resume where they left off.
        if steps == 11:
            opt.lr *= .4
            rule.param_groups[0]["lr"] *= .4
        batches = [(torch.randn((7+i, 13)), torch.randint(0, 5, (7+i,))) for i in range(count)]
        limit = .25 if extra else None
        objectives = (BF.cross_entropy(model(b.tensor(x.tolist()), extra), y.tolist())
                      for x, y in batches)
        run = opt.run(objectives, max_grad_norm=limit)
        assert run.verify()
        history = []
        for x, y in batches:
            rule.zero_grad()
            loss = F.cross_entropy(reference(x, extra), y)
            history.append(loss.item())
            loss.backward()
            if limit is not None:
                torch.nn.utils.clip_grad_norm_(reference.parameters(), limit, foreach=False)
            rule.step()
        steps += count
        compare(b.tensor(run.losses), torch.tensor(history), (optimizer, steps, "loss log"))
        state = opt.state
        for name, p in model.named_parameters():
            rp = reference.get_parameter(name)
            compare(p, rp, (optimizer, steps, name))
            for key, value in rule.state[rp].items():
                if key == "step":
                    assert state[p][key] == int(value)
                else:
                    compare(state[p][key], value, (optimizer, steps, name, key))
    return steps


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(816)
    b.manual_seed(1709)
    compare = Compare()
    primitives(compare)
    print(f"VJPs, broadcasting, matmul, reductions and losses agree on {compare.values} values", flush=True)
    steps = 0
    settings = [
        ("SGD", {"lr": .023}), ("SGD", {"lr": .012, "momentum": .83}),
        ("Adam", {"lr": .0025, "betas": (.8, .93), "eps": 1e-7}),
        ("AdamW", {"lr": .0017, "weight_decay": .03}),
    ]
    for name, kwargs in settings:
        steps += train(compare, name, kwargs)
    print(f"PyTorch {torch.__version__}, {steps} residual updates, {compare.values} values, "
          f"max |error| {compare.peak:.6g}")
    print("All resumed parameters and optimizer buffers match Boros byte for byte")
    compare = Compare()
    steps = sum(closed(compare, name, kwargs) for name, kwargs in settings)
    print(f"{steps} closed graph updates, {compare.values} values, max |error| {compare.peak:.6g}")


if __name__ == "__main__":
    main()
