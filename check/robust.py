#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Robust regression boundaries, live thresholds and checked optimizer replay."""

import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boros as b
from boros import nn
from boros._graph import Node
from boros.nn import functional as F


CASES = (
    (nn.L1Loss, F.l1_loss, {}),
    (nn.SmoothL1Loss, F.smooth_l1_loss, {"beta": 0.}),
    (nn.SmoothL1Loss, F.smooth_l1_loss, {"beta": .5}),
    (nn.HuberLoss, F.huber_loss, {"delta": .5}),
)


def reference(error, *, beta=None, delta=None):
    d = abs(error)
    if not beta and not delta:
        return d, float((error > 0) - (error < 0))
    edge = delta or beta
    if d < edge:
        value, slope = .5*d*d, error
    else:
        value, slope = edge*(d-.5*edge), math.copysign(edge, error)
    if beta:
        return value/beta, slope/beta
    return value, slope


class Regression(TestCase):
    def test_edges_and_seeds(self):
        edge = .5
        pos = [.125, math.nextafter(edge, 0.), edge, math.nextafter(edge, 1.), 2.]
        residuals = [-d for d in reversed(pos)] + [-0., 0.] + pos
        seeds = [(-1)**i * (i+1) for i in range(len(residuals))]
        for cls, fn, options in CASES:
            x = b.tensor(residuals, requires_grad=True)
            y = b.zeros_like(x, requires_grad=True)
            actual = cls(reduction="none", **options)(x, y)
            values, slopes = zip(*(reference(e, **options) for e in residuals), strict=True)
            self.assertEqual(actual.tolist(), list(values))
            self.assertEqual(fn(x, y, reduction="sum", **options).item(), sum(values))
            self.assertAlmostEqual(fn(x, y, **options).item(), sum(values)/len(values))
            actual.backward(b.tensor(seeds))
            expected = [a*s for a, s in zip(slopes, seeds, strict=True)]
            self.assertEqual(x.grad.tolist(), expected)
            self.assertEqual(y.grad.tolist(), [-g for g in expected])

    def test_extreme_scales(self):
        # Avoid d*d in the linear tail, d/beta when d is huge, and subtracting
        # nearly equal large values to recover a tiny quadratic loss.
        for loss, d, value, slope in (
                (nn.L1Loss(), 2.**500, 2.**500, 1.),
                (nn.HuberLoss(), 2.**500, 2.**500, 1.),
                (nn.HuberLoss(delta=2.**-900), 2.**500, 2.**-400, 2.**-900),
                (nn.HuberLoss(delta=2.**500), 2.**-400, 2.**-801, 2.**-400),
                (nn.SmoothL1Loss(beta=2.**500), 2.**500, 2.**499, 1.),
                (nn.SmoothL1Loss(beta=2.**-900), 2.**500, 2.**500, 1.),
                (nn.SmoothL1Loss(beta=2.**-898), 2.**-900, 2.**-903, .25),
                (nn.SmoothL1Loss(beta=2.**-1074), 2.**-1074, 2.**-1074, 1.),
                (nn.SmoothL1Loss(), 2.**-400, 2.**-801, 2.**-400)):
            x, y = b.tensor(-d, requires_grad=True), b.tensor(0., requires_grad=True)
            z = loss(x, y)
            self.assertEqual(z.item(), value)
            z.backward()
            self.assertEqual(x.grad.item(), -slope)
            self.assertEqual(y.grad.item(), slope)

    def test_stays_symbolic(self):
        for cls, _, options in CASES:
            for track in (False, True):
                x = b.tensor([-2., .25], requires_grad=track)
                y = b.tensor([0., .5])
                with patch.object(Node, "read", side_effect=AssertionError("host tensor read")):
                    value = cls(**options)(x, y)
                self.assertEqual(value.requires_grad, track)
            with b.no_grad():
                self.assertFalse(cls(**options)(x, y).requires_grad)

    def test_broadcast_and_validation(self):
        for cls, fn, options in CASES:
            x = b.tensor([[0.], [1.]], requires_grad=True)
            y = b.tensor([-1., 0., 1.], requires_grad=True)
            with self.assertWarnsRegex(UserWarning, fn.__name__ + r" broadcasts .*to \(2, 3\)"):
                out = fn(x, y, reduction="none", **options)
            self.assertEqual(out.shape, (2, 3))
            out.sum().backward()
            slope = options.get("delta", 1.)
            self.assertEqual(x.grad.tolist(), [[0.], [2*slope]])
            self.assertEqual(y.grad.tolist(), [-2*slope, -slope, slope])
            with self.assertRaisesRegex(ValueError, "reduction"):
                cls(reduction="average", **options)
            with self.assertRaisesRegex(ValueError, "reduction"):
                fn(x, x, reduction="batchmean", **options)
            with self.assertRaises(ValueError):
                fn([1, 2], [1, 2, 3], **options)
            with self.assertRaises(ValueError):
                fn([1., 2.], [True, False], **options)
        for cls, fn, name in ((nn.HuberLoss, F.huber_loss, "delta"),
                              (nn.SmoothL1Loss, F.smooth_l1_loss, "beta")):
            invalid = [True, -1., math.inf, math.nan, "1", 10**500, b.tensor(1.)]
            if name == "delta":
                invalid.extend([0., -0.])
            for value in invalid:
                with self.assertRaisesRegex(ValueError, name):
                    cls(**{name: value})
                with self.assertRaisesRegex(ValueError, name):
                    fn(1., 2., **{name: value})

    def test_repeat_matches_eager(self):
        for cls, _, options in CASES:
            fn = cls(reduction="sum", **options)

            def make():
                x = nn.Parameter([-1.75, -.5, 0., .125, .5, 1.75])
                y = nn.Parameter([0.]*6)
                return x, y, b.optim.SGD([x, y], lr=.1875, momentum=.5)

            x, y, opt = make()
            run = opt.run(fn(x, y), repeat=15)
            self.assertTrue(run.verify())
            a, c, eager = make()
            for expected in run.losses:
                eager.zero_grad()
                actual = fn(a, c)
                self.assertEqual(actual.item(), expected)
                actual.backward()
                eager.step()
            for u, v in ((x, a), (y, c)):
                self.assertEqual(u.tolist(), v.tolist())
                self.assertEqual(opt.state[u]["momentum_buffer"].tolist(),
                                 eager.state[v]["momentum_buffer"].tolist())

    def test_checkpoint_binds_threshold(self):
        def learner(loss):
            net = nn.Linear(2, 1)
            net.criterion = loss
            return net, b.optim.AdamW(net.parameters(), lr=.01)

        for cls, name in ((nn.HuberLoss, "delta"), (nn.SmoothL1Loss, "beta")):
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "trained.safetensors"
                net, opt = learner(cls(**{name: .25}))
                x, y = b.tensor([[1., 2.], [3., 4.]]), b.zeros(2, 1)
                opt.run(net.criterion(net(x), y), repeat=3)
                head = b.save_checkpoint(path, net, opt)
                receiver, other = learner(cls(**{name: .5}))
                before = receiver.weight.tolist()
                with self.assertRaisesRegex(ValueError, "structure"):
                    b.load_checkpoint(path, receiver, other, expect=head)
                self.assertEqual(receiver.weight.tolist(), before)
                self.assertFalse(other.state)
                receiver.criterion = cls(**{name: .25})
                b.load_checkpoint(path, receiver, other, expect=head)
                expected = opt.run(net.criterion(net(x), y), repeat=5)
                self.assertEqual(other.run(receiver.criterion(receiver(x), y), repeat=5), expected)

    def test_outlier(self):
        x = b.arange(-10, 11)/4
        y = b.tensor([1.8*(i/4) - .7 + .02*(i%5-2) + (24 if i == 10 else 0)
                      for i in range(-10, 11)])

        def fit(loss):
            w, c = nn.Parameter(0.), nn.Parameter(0.)
            opt = b.optim.SGD([w, c], lr=.15)
            run = opt.run(loss(w*x + c, y), repeat=80)
            self.assertTrue(run.verify())
            return abs(w.item()-1.8) + abs(c.item()+.7)

        self.assertLess(fit(nn.HuberLoss(delta=.5)), .08)
        self.assertGreater(fit(nn.MSELoss()), 2.)


if __name__ == "__main__":
    with b.session():
        main()
