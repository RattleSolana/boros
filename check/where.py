#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Static and live masks, selected pullbacks and comparisons during replay."""

from importlib.util import find_spec
from pathlib import Path
import sys
from unittest import TestCase, main, skipUnless
from unittest.mock import patch

if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boros as b
from boros import nn, optim
from boros._graph import Node, Op, reverse_order
from boros.nn import functional as F


def signs(x):
    return [v.hex() for v in x.tolist()]


def signed_zero(test, mask):
    x = b.tensor([0., -0., 0., -0.], requires_grad=True)
    for value in (0., -0., 2.):
        expected = signs(b.tensor([value, value, 0., -0.]))
        test.assertEqual(signs(x.masked_fill(mask, value)), expected)
        test.assertEqual(signs(b.where(mask, value, x)), expected)
        test.assertEqual(signs(x.where(~mask, value)), expected)
    y = b.where(mask, x, -x)
    test.assertEqual(signs(y), signs(b.tensor([0., -0., -0., 0.])))
    y.sum().backward()
    test.assertEqual(x.grad.tolist(), [1., 1., -1., -1.])


class Static(TestCase):
    def test_selection(self):
        signed_zero(self, b.tensor([True, True, False, False]))
        x = b.tensor([[1., 2., 3.]], requires_grad=True)
        v = b.tensor(-0., requires_grad=True)
        out = x.masked_fill(b.tensor([[True], [False]]), v)
        self.assertEqual(out.shape, (2, 3))
        self.assertEqual(signs(out[0]), signs(b.tensor([-0.]*3)))
        out.sum().backward()
        self.assertEqual(x.grad.tolist(), [[1., 1., 1.]])
        self.assertEqual(v.grad.item(), 3.)

    def test_bytes(self):
        mask = b.tensor([-2, 1, 0]) > 0
        self.assertEqual(mask, b.tensor([False, True, False]))
        self.assertEqual(hash(mask), hash(b.Mask(mask)))
        self.assertEqual(mask.expand(2, -1).shape, (2, 3))
        self.assertIsNone(mask._flags)
        x = b.ones(65, 67, requires_grad=True)
        out = x.masked_fill(b.ones(65, 1, dtype=b.bool), 0.)
        self.assertEqual(out._node.op, Op.GATHER)
        self.assertEqual(out._node.parents, (x._node,))
        self.assertEqual(out.sum().item(), 0.)
        out.sum().backward()
        self.assertEqual(x.grad.sum().item(), 0.)

    def test_mixed_values(self):
        # The first leaf selects a mask. A later number must not become a flag.
        for data in ([True, 2.5], [False, 0], [[True, .1], [False, 7.]], [2.5, True]):
            for make in (b.tensor, b.as_tensor):
                with self.subTest(data=data, make=make.__name__), self.assertRaises(ValueError):
                    make(data)
        # An explicit mask still converts every value.
        for mask in (b.tensor([True, 2.5, 0], dtype=b.bool), b.Mask([True, 2.5, 0])):
            self.assertEqual(mask.tolist(), [True, True, False])

    def test_invalid(self):
        x, m = b.ones(2, 3), b.ones(3, dtype=b.bool)
        for fn in (lambda: b.where(x, x, 0.), lambda: b.where(m, m, x),
                   lambda: b.where(m, b.ones(2), x), lambda: b.where(m, x, float("nan")),
                   lambda: x.masked_fill(x, 0.), lambda: x.masked_fill(m, b.ones(1)),
                   lambda: x.masked_fill(m, True), lambda: m & x,
                   lambda: m.reshape(2), lambda: m.expand(2, 2)):
            with self.assertRaises(ValueError):
                fn()

    def test_symbolic(self):
        x = nn.Parameter([[1.], [-1.]])
        y = nn.Parameter([2., 1., 0.])
        with patch.object(Node, "read", side_effect=AssertionError("host tensor read")):
            mixed = ((x < 0) & y.ge(1)) | (x.eq(y) & ~b.tensor([False, True, False]))
            mask = mixed.view(-1).reshape(1, 2, 3).expand(4, -1, -1)[:, :, ::-1]
            self.assertEqual((mask.numel(), mask.ndim, len(mask)), (24, 3, 4))
            self.assertEqual(mask.shape, (4, 2, 3))
            self.assertFalse(mask.requires_grad)
            out = b.where(mask, y, -y).masked_fill(~mask, 0.)
            self.assertEqual(out.shape, (4, 2, 3))
            nodes, active = reverse_order(out.sum()._node)
            self.assertIn(x._node, nodes)
            self.assertNotIn(x._node, active)
            self.assertIn(y._node, active)
            self.assertTrue(all(not node.tracked for node in nodes if node.op in (Op.LT, Op.EQ)))
            self.assertEqual(sum(n.op == Op.GATE for n in nodes), 3)
            inner = b.where(x < 0, 1., 0.)
            self.assertFalse(inner.requires_grad)
            self.assertIsNotNone((inner.eq(1.) & (b.zeros(1) < inner))._flags)
            # A no_grad operation on a static expression should remain lazy.
            with b.no_grad():
                lazy = (b.ones(2) + 1.).reshape(2) * 3.
                self.assertIsNone(lazy._node.data)
            large = b.ones(257, 263, requires_grad=True)
            gated = large.masked_fill(large > 0., 0.)
            nodes, _ = reverse_order(gated.sum()._node)
            self.assertEqual(sum(n.op == Op.GATE for n in nodes), 1)
            self.assertFalse(any(n.offsets for n in nodes))


class Live(TestCase):
    def test_comparisons(self):
        x = nn.Parameter([[-1.], [0.], [1.]])
        y = b.tensor([0., -0., 1.])
        detached = x.detach()
        for name in ("eq", "ne", "lt", "le", "gt", "ge"):
            mask = getattr(x, name)(y)
            fixed = getattr(detached, name)(y)
            self.assertEqual(mask, fixed)
            self.assertEqual(hash(mask), hash(fixed))
            self.assertEqual(repr(mask), repr(fixed))
            self.assertEqual(mask.tolist(), [v.tolist() for v in fixed])
            self.assertEqual(mask[1:, ::-1], fixed[1:, ::-1])
            self.assertEqual((mask | ~mask).tril(), (fixed | ~fixed).tril())
            self.assertEqual((mask & ~mask).triu(), (fixed & ~fixed).triu())
            self.assertEqual(bool(mask[0, 0]), fixed[0, 0].item())
        with self.assertRaises(ValueError):
            bool(x < 0)
        self.assertEqual(x[x > 0].tolist(), [1.])

    @skipUnless(find_spec("numpy"), "NumPy unavailable")
    def test_numpy(self):
        import numpy as np
        mask = nn.Parameter([-1., 2.]) >= 0
        arr = np.asarray(mask)
        self.assertEqual(arr.dtype, np.bool_)
        arr[:] = False
        self.assertEqual(mask.tolist(), [False, True])

    def test_signed_zero(self):
        signed_zero(self, nn.Parameter([1., 2., 0., -1.]) > 0)

    def test_condition_only_gradient(self):
        p = nn.Parameter([1., 2., 3.])
        q = nn.Parameter([3., 4., 5.])
        threshold = nn.Parameter([-1., 0., 2.])
        intermediate = threshold*2
        intermediate.retain_grad()
        mask = intermediate > 0
        z = b.where(mask, p, q).sum()
        with self.assertRaisesRegex(ValueError, "connected"):
            b.autograd.grad(z, threshold)
        dp, dq, dt = b.autograd.grad(z, (p, q, threshold), allow_unused=True, retain_graph=True)
        self.assertEqual(dp.tolist(), [0., 0., 1.])
        self.assertEqual(dq.tolist(), [1., 1., 0.])
        self.assertIsNone(dt)
        z.backward()
        self.assertIsNone(threshold.grad)
        self.assertIsNone(intermediate.grad)
        # A comparison-only expression did not spend its own backward pass.
        intermediate.sum().backward()
        self.assertEqual(threshold.grad.tolist(), [2., 2., 2.])
        self.assertFalse(b.where(mask, 1., 0.).requires_grad)

    def test_broadcast_and_fill(self):
        x, y = nn.Parameter([[1.], [2.]]), nn.Parameter([3., 4., 5.])
        mask = x > nn.Parameter([0., 1., 2.])
        out = x.where(mask, y)
        self.assertEqual(out.tolist(), [[1., 4., 5.], [2., 2., 5.]])
        out.backward([[1., 2., 3.], [4., 5., 6.]])
        self.assertEqual(x.grad.tolist(), [[1.], [9.]])
        self.assertEqual(y.grad.tolist(), [0., 2., 9.])
        row, v = nn.Parameter([[0., -0., 2.]]), nn.Parameter(-0.)
        filled = row.masked_fill(nn.Parameter([[1.], [-1.]]) > 0, v)
        self.assertEqual(signs(filled[0]), signs(b.tensor([-0.]*3)))
        self.assertEqual(signs(filled[1]), signs(row[0]))
        filled.sum().backward()
        self.assertEqual(row.grad.tolist(), [[1., 1., 1.]])
        self.assertEqual(v.grad.item(), 3.)

    def test_condition_only_optimizer(self):
        p, condition = nn.Parameter(2.), nn.Parameter(.75)
        opt = optim.SGD([p, condition], lr=.25, momentum=.5)
        (p+condition).backward()
        opt.step()
        before = opt.state[condition]
        run = opt.run(p.where(condition > 0, -p), repeat=3)
        self.assertTrue(run.verify())
        self.assertEqual(condition.item(), .5)
        self.assertEqual(opt.state[condition]["step"], before["step"])
        self.assertEqual(opt.state[condition]["momentum_buffer"].item(),
                         before["momentum_buffer"].item())

    def test_repeated_flips(self):
        for objective, start, losses in (
                (lambda p: b.where(p > 0, p, -p), .5, (.5,)*4),
                (lambda p: p.where(p.eq(0), -p), 0., (0., 1., 0., 1.)),
                (lambda p: p.masked_fill(p.lt(0), -2.), .5, (.5, -2., -2., -2.)),
                (lambda p: p.masked_fill(p.le(0), -0.), .5, (.5, -0., -0., -0.))):
            p = nn.Parameter(start)
            run = optim.SGD([p], lr=1.).run(objective(p), repeat=4)
            self.assertTrue(run.verify())
            self.assertEqual([v.hex() for v in run.losses], [v.hex() for v in losses])
            q = nn.Parameter(start)
            eager = optim.SGD([q], lr=1.)
            for expected in losses:
                eager.zero_grad()
                value = objective(q)
                self.assertEqual(value.item().hex(), expected.hex())
                value.backward()
                eager.step()
            self.assertEqual(p.item(), q.item())

    def test_views_and_host_snapshots(self):
        p = nn.Parameter([[.5], [-.5]])
        condition = ((p.ge(0) & ~p.eq(0)) | b.tensor(False)).view(1, -1).expand(2, -1)
        self.assertEqual(condition.tolist(), [[True, False]]*2)
        # Reading a mask does not freeze it for a later graph run.
        value = b.where(condition[0], p.view(-1), -p.view(-1)).sum()
        run = optim.SGD([p], lr=1.).run(value, repeat=4)
        self.assertEqual(run.losses, (1.,)*4)
        self.assertTrue(run.verify())
        p = nn.Parameter([.5, -.5])
        chosen = p[p > 0]
        run = optim.SGD([p], lr=1.).run(chosen.sum(), repeat=3)
        self.assertEqual(run.losses, (.5, -.5, -1.5))
        self.assertEqual(p.tolist(), [-2.5, -.5])

    def test_no_grad(self):
        p = nn.Parameter(.5)
        condition = p > 0
        with b.no_grad():
            fixed = p > 0
            sign = b.where(condition, 1., -1.)
        self.assertFalse(sign.requires_grad)
        self.assertIsNone(fixed._flags)
        run = optim.SGD([p], lr=1.).run(sign*p, repeat=3)
        self.assertEqual(run.losses, (.5, -.5, -1.5))

    def test_chained_conditions(self):
        p = nn.Parameter(.5)
        sign = b.where(p > 0, 1., -1.)
        self.assertEqual(sign.item(), 1.)
        m = (sign + 1.).eq(2.)
        self.assertTrue(m.item())
        loss = p.where(m, -p)
        run = optim.SGD([p], lr=1.).run(loss, repeat=4)
        self.assertEqual(run.losses, (.5,)*4)
        q = nn.Parameter(.5)
        m = (b.where(q > 0, 1., -1.) + 1.).eq(2.)
        verified = optim.SGD([q], lr=1.).run(q.where(m, -q), repeat=4, verify=run)
        self.assertEqual(verified.request, run.request)
        self.assertEqual(q.item(), p.item())

    def test_detached_conditions(self):
        p = nn.Parameter(.5)
        mask = p > 0
        sign = b.where(mask, 1., -1.)
        with b.no_grad():
            fixed = sign + 0.
            for frozen in (~mask, mask.reshape(()), mask.expand(()), mask.expand(2),
                           mask & mask, b.Mask(mask)):
                self.assertIsNone(frozen._flags)
        for val in (sign.detach(), fixed):
            self.assertFalse(val._node.live)
        run = optim.SGD([p], lr=1.).run(fixed*p, repeat=3)
        self.assertEqual(run.losses, (.5, -.5, -1.5))

    def test_alias_and_stale_condition(self):
        p, q = nn.Parameter(.5), nn.Parameter(-1.)
        shared = p * 2.
        shared.retain_grad()
        shared.where(shared > q, shared).backward()
        self.assertEqual(shared.grad.item(), 1.)
        self.assertEqual(p.grad.item(), 2.)
        self.assertIsNone(q.grad)
        # A released intermediate is safe along a condition-only edge.
        p.where(shared > q, -p).backward()
        self.assertEqual(p.grad.item(), 3.)
        loss = p.where(q > 0., -p)
        with b.no_grad():
            q.copy_(2.)
        with self.assertRaisesRegex(RuntimeError, "changed"):
            loss.backward()
        self.assertEqual(p.grad.item(), 3.)

    def test_live_attention(self):
        q, k, v = b.zeros(1, 1), b.zeros(2, 1), b.tensor([[3.], [6.]])
        p = nn.Parameter([.5, -.5])
        seen = p > 0
        out = F.scaled_dot_product_attention(q, k, v, seen)
        loss = out.sum() + p.where(seen, -p).sum()
        run = optim.SGD([p], lr=1.).run(loss, repeat=4)
        self.assertEqual(run.losses, (4., 7., 4., 7.))
        self.assertTrue(run.verify())
        layer = nn.MultiheadAttention(1, 1, bias=False, add_zero_attn=True, add_bias_kv=True)
        for param in layer.parameters():
            param.requires_grad_(False)
        layer.in_proj_weight.copy_([[0.], [0.], [1.]])
        layer.out_proj.weight.copy_([[1.]])
        layer.bias_k.copy_(b.zeros_like(layer.bias_k))
        layer.bias_v.copy_(b.zeros_like(layer.bias_v))
        p = nn.Parameter([.5, -.5])
        blocked = p > 0
        out, _ = layer(q, k, v, key_padding_mask=blocked)
        loss = out.sum() + p.where(blocked, -p).sum()
        run = optim.SGD([p], lr=1.).run(loss, repeat=4)
        self.assertEqual(run.losses, (3., 2., 3., 2.))
        self.assertTrue(run.verify())


if __name__ == "__main__":
    main()
