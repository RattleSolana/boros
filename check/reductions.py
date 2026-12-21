#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reduction edge cases, pullbacks and repeated checked graph assignments."""

import math
from pathlib import Path
import sys
from unittest import TestCase, main
from unittest.mock import patch

if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boros as b
from boros import nn, optim
from boros._graph import Node


OPS = ("min", "argmin", "amin", "amax", "logsumexp", "std", "std_mean", "var_mean")


class Reductions(TestCase):
    def test_first_minimum(self):
        x = nn.Parameter([[2., -1., -1.], [3., 3., -2.]])
        values, indices = x.min(-1, keepdim=True)
        self.assertEqual(values.tolist(), [[-1.], [-2.]])
        self.assertEqual(indices.tolist(), [[1.], [2.]])
        self.assertEqual(x.argmin(0).tolist(), [0., 0., 1.])
        self.assertFalse(indices.requires_grad)
        self.assertEqual(indices.dtype, b.float64)
        self.assertEqual(b.argmin(x, keepdim=True).tolist(), [[5.]])
        values.backward([[2.], [-3.]])
        self.assertEqual(x.grad.tolist(), [[0., 2., 0.], [0., 0., -3.]])
        # A flat length above 4,096 requires a second row selection.
        data = [[2.]*67 for _ in range(65)]
        data[63][65] = data[64][0] = -3.
        self.assertEqual(b.argmin(b.tensor(data)).item(), 63*67+65)

    def test_shared_ties(self):
        # Unequal numbers of winners in each row rule out averaging local
        # pullbacks independently, which would weight the lone winner twice.
        data = [[[4., 4.], [2., 0.]], [[4., 1.], [2., 2.]]]
        for name, sign in (("amax", 1.), ("amin", -1.)):
            x = nn.Parameter(b.tensor(data)*sign)
            y = getattr(x, name)((-1, 0), keepdim=True)
            self.assertEqual(y.tolist(), [[[4.*sign], [2.*sign]]])
            y.backward([[[6.], [-3.]]])
            self.assertEqual(x.grad.tolist(), [[[2., 2.], [-1., 0.]], [[2., 0.], [-1., -1.]]])
        x = nn.Parameter([2., -3., -3., -3.])
        x.min().backward(3.)
        self.assertEqual(x.grad.tolist(), [0., 1., 1., 1.])

    def test_signed_zero(self):
        # First occurrence fixes the sign even when the pullback is shared.
        for first in (-0., 0.):
            x = nn.Parameter([first, -first])
            for value in (x.min(), x.min(0).values, x.amin(), x.amax()):
                self.assertEqual(value.item().hex(), first.hex())
            self.assertEqual(x.argmin().item().hex(), (0.).hex())
            self.assertEqual(x.std().item().hex(), (0.).hex())
            x.amin().backward()
            self.assertEqual(x.grad.tolist(), [.5, .5])

    def test_statistics(self):
        x = nn.Parameter([[1., 3.], [.1, .1]])
        std, mean = b.std_mean(x, -1, correction=0)
        self.assertEqual(std.tolist(), [1., 0.])
        self.assertEqual(mean.tolist(), [2., .1])
        (std*2 + mean*4).sum().backward()
        self.assertEqual(x.grad.tolist(), [[1., 3.], [2., 2.]])
        x = nn.Parameter([1., 3.])
        var, mean = x.var_mean()
        self.assertEqual((var.item(), mean.item()), (2., 2.))
        (var*2 + mean*4).backward()
        self.assertEqual(x.grad.tolist(), [-2., 6.])
        x = nn.Parameter([.1]*7)
        self.assertEqual(x.std().item(), 0.)
        x.std().backward()
        self.assertEqual(x.grad.tolist(), [0.]*7)

    def test_finite_extremes(self):
        for radius in (2.**500, 2.**-900, 2.**-1074):
            x = nn.Parameter([-radius, radius])
            std, mean = x.std_mean(correction=0)
            self.assertEqual((std.item(), mean.item()), (radius, 0.))
            std.backward()
            self.assertEqual(x.grad.tolist(), [-.5, .5])
        x = nn.Parameter([-2.**-900, 2.**-900])
        var, _ = x.var_mean(correction=0)
        self.assertEqual(var.item(), 0.)
        var.backward()
        self.assertEqual(x.grad.tolist(), x.tolist())
        x = nn.Parameter([1e16, 1e16+2.])
        self.assertEqual(x.std(correction=0).item(), 1.)
        # Unrepresentable variance is still rejected by the native bounds.
        with self.assertRaises(ValueError):
            b.tensor([0., 2.**300]).var_mean()[0].item()

    def test_logsumexp(self):
        x = nn.Parameter([[1e3, 1e3], [-1e3, -1e3], [-2.**500, 2.**500]])
        y = x.logsumexp(-1)
        self.assertEqual(y.tolist(), [1e3+math.log(2), -1e3+math.log(2), 2.**500])
        y.backward([2., -4., 3.])
        self.assertEqual(x.grad.tolist(), [[1., 1.], [-2., -2.], [0., 3.]])

    def test_shape_and_aliases(self):
        x = b.tensor(3.)
        for name in OPS:
            options = {"correction": 0} if name.startswith(("std", "var")) else {}
            for d in (-1, 0):
                result = getattr(b, name)(input=x, dim=d, keepdim=True, **options)
                for t in result if isinstance(result, tuple) else (result,):
                    self.assertEqual(t.shape, ())
        x = b.arange(24).reshape(2, 3, 4)
        for name in ("amin", "amax", "std", "logsumexp"):
            fn = getattr(x, name)
            self.assertEqual(fn((0, -1)).tolist(), fn([2, 0], True).reshape(3).tolist())
            self.assertEqual(fn(()).shape, ())

    def test_symbolic(self):
        for track in (False, True):
            x = b.ones(2, 3, requires_grad=track)
            with patch.object(Node, "read", side_effect=AssertionError("host read")):
                for name in OPS:
                    result = getattr(x, name)(-1)
                    y = result[0] if isinstance(result, tuple) else result
                    self.assertEqual(y.requires_grad, track and name != "argmin")
                self.assertFalse(x.argmin().requires_grad)
        with b.no_grad():
            values = [x.std(), x.var_mean()[1], x.min().amin(), x.logsumexp(-1), x.argmin()]
            x.copy_(b.zeros_like(x))
        self.assertFalse(any(y._node.live or y.requires_grad for y in values))
        self.assertEqual(values[1].item(), 1.)
        self.assertEqual(values[2].item(), 1.)

    def test_invalid(self):
        x = b.ones(2, 3)
        for name in OPS:
            fn = getattr(x, name)
            for dim in (-3, 2, True, .5, "0", (-1, 1), [1, 1]):
                with self.assertRaises(ValueError):
                    fn(dim)
            with self.assertRaises(ValueError):
                fn(0, keepdim=1)
            with self.assertRaises(ValueError):
                getattr(b, name)(b.tensor(True), 0)
        for fn in (x.min, x.argmin):
            with self.assertRaises(ValueError):
                fn((0,))
        with self.assertRaises(ValueError):
            x.logsumexp(None)
        for fn in (x.std, x.std_mean, x.var_mean):
            for correction in (-1, 2, True, 0., float("nan")):
                with self.assertRaises(ValueError):
                    fn(0, correction=correction)

    def test_index_dependency(self):
        x = nn.Parameter([2., -1., 4.])
        w = nn.Parameter([3., 4., 5.])
        selected = b.arange(3).eq(x.argmin())
        loss = b.where(selected, w, 0.).sum()
        dx, dw = b.autograd.grad(loss, (x, w), allow_unused=True)
        self.assertIsNone(dx)
        self.assertEqual(dw.tolist(), [0., 1., 0.])

    def test_repeated_graph(self):
        def indices(p):
            return p.abs().sum() + p.argmin() + p.min(1).indices[0]*3

        for initial, objective, losses in (
                ([[.5, -.5], [-.5, .5]], indices, (6., 2., 6., 2.)),
                ([.5, -.5], lambda p: p.amax() - p.amin() + p.argmin(), (2., 1., 2., 1.)),
                ([1., 0., 0.], lambda p: p.amax(), (1., 0., -1./3)),
                ([-.5, .5], lambda p: p.std(correction=0), (.5, 0., 0.)),
                ([-.5, .5], lambda p: p.var_mean(correction=0)[0], (.25, 0., 0.))):
            p = nn.Parameter(initial)
            loss = objective(p)
            self.assertEqual(loss.item(), losses[0])
            run = optim.SGD([p], lr=1.).run(loss, repeat=len(losses))
            self.assertEqual(run.losses, losses)
            self.assertTrue(run.verify())
            q = nn.Parameter(initial)
            replay = optim.SGD([q], lr=1.).run(objective(q), repeat=len(losses), verify=run)
            self.assertEqual(run.request, replay.request)
            self.assertEqual(p.tolist(), q.tolist())


if __name__ == "__main__":
    main()
