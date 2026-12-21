#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Public dynamic graph and optimizer contracts, with no dependency on PyTorch."""

import math
from pathlib import Path
import sys
from unittest import TestCase, main
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boros as b
from boros import nn
from boros.nn import functional as F


class Tensors(TestCase):
    def test_row_windows_match_explicit_maps(self):
        from itertools import product

        from boros import _layout as plan

        kept = 0
        for dims in ((4,), (3, 1), (3, 4), (2, 3, 4), (2, 1, 2, 1, 3)):
            for steps in product((0, 1, 2, 3, 4, 6, 12, -1), repeat=len(dims)):
                stride = plan.row_window(dims, steps)
                if stride is None:
                    continue
                kept += 1
                expanded = plan.offsets(plan.matrix(dims), (stride, 1), start=42)
                self.assertEqual(expanded, plan.offsets(dims, steps, start=42))
        self.assertGreater(kept, 100)
        self.assertEqual(plan.row_window((65, 64, 3), (192, 3, 1)), 192)
        self.assertIsNone(plan.row_window((65, 64, 3), (256, 3, 1)))
        self.assertIsNone(plan.row_window((3, 4), (-4, 1)))

    def test_broadcast(self):
        a = b.tensor([[1], [2], [3]], requires_grad=True)
        v = b.tensor([0, 1, 2, 3], requires_grad=True)
        s = b.tensor(-2, requires_grad=True)
        out = s * (a + v)
        self.assertEqual(out.shape, (3, 4))
        self.assertEqual(out.sum(0).tolist(), [-12, -18, -24, -30])
        self.assertEqual(out.mean(1, True).shape, (3, 1))
        out.sum().backward()
        self.assertEqual(a.grad.tolist(), [[-8], [-8], [-8]])
        self.assertEqual(v.grad.tolist(), [-6]*4)
        self.assertEqual(s.grad.item(), 42)
        self.assertEqual(out.argmax(-1).tolist(), [0]*3)

    def test_mse_broadcast_warning(self):
        prediction = b.tensor([[1.], [2.], [3.]])
        target = b.tensor([1., 2., 3.])
        with self.assertWarnsRegex(UserWarning, r"mse_loss broadcasts .*to \(3, 3\)"):
            losses = nn.MSELoss(reduction="none")(prediction, target)
        self.assertEqual(losses.shape, (3, 3))
        self.assertEqual(losses.mean().item(), 4/3)
        self.assertEqual(F.mse_loss(prediction, target.unsqueeze(1)).item(), 0.)

    def test_shapes(self):
        x = b.tensor([[1, 2, 3], [4, 5, 6]])
        self.assertEqual(x.T.shape, (3, 2))
        self.assertEqual(x.T.flatten().tolist(), [1, 4, 2, 5, 3, 6])
        self.assertEqual(x.view(3, -1).tolist(), [[1, 2], [3, 4], [5, 6]])
        self.assertEqual(x.sum(dim=0, keepdim=True).tolist(), [[5, 7, 9]])
        self.assertEqual(b.tensor(9).expand(2, 1).tolist(), [[9], [9]])
        self.assertEqual(x.mean().item(), 3.5)
        self.assertEqual((b.ones(3) @ b.ones(3)).shape, ())
        self.assertEqual((x @ b.ones(3)).tolist(), [6, 15])
        self.assertEqual((b.ones(2) @ x).tolist(), [5, 7, 9])

    def test_vjp(self):
        x = b.tensor([1, -3], requires_grad=True)
        y = x.square()
        y.retain_grad()
        z = x * 7 - y
        with self.assertRaises(ValueError):
            z.backward()
        with self.assertRaises(ValueError):
            z.backward(b.tensor([[1, 1]]))
        z.backward([1, -2], retain_graph=True)
        self.assertEqual(y.grad.tolist(), [-1, 2])
        self.assertEqual(x.grad.tolist(), [5, -26])
        z.backward([1, 1])
        self.assertEqual(y.grad.tolist(), [-2, 1])
        self.assertEqual(x.grad.tolist(), [10, -13])
        self.assertIsNone(z.grad)
        with self.assertRaisesRegex(RuntimeError, "retain_graph"):
            z.backward([1, 1])
        self.assertEqual(y.tolist(), [1, 9])
        self.assertEqual(z.tolist(), [6, -30])
        self.assertEqual((x * x).grad, None)
        self.assertEqual(x.grad.requires_grad, False)

    def test_selective_grad(self):
        x = b.tensor(3, requires_grad=True)
        y = x * 4
        u = b.tensor(2, requires_grad=True)
        z = y*x + x
        with self.assertRaisesRegex(ValueError, "connected"):
            b.autograd.grad(z, [x, u])
        a, c, d, g = b.autograd.grad(z, (x, y, u, x), allow_unused=True)
        self.assertEqual((a.item(), c.item(), d, g.item()), (25, 3, None, 25))
        self.assertIsNone(x.grad)
        self.assertIsNone(y.grad)

    def test_detach(self):
        x = b.tensor(3, requires_grad=True)
        with b.no_grad():
            a = x * x
            with b.enable_grad():
                self.assertTrue((x * x).requires_grad)
            self.assertFalse(b.is_grad_enabled())
        self.assertTrue(b.is_grad_enabled())
        self.assertFalse(a.requires_grad)
        ((a + x) * x.detach()).backward()
        self.assertEqual(x.grad.item(), 3)
        with self.assertRaises(ValueError):
            x.copy_(b.tensor(4))
        old = x * 2
        with b.no_grad():
            x.copy_(b.tensor(4))
        self.assertEqual(old.item(), 6)
        with self.assertRaisesRegex(RuntimeError, "changed"):
            old.backward()
        self.assertEqual(x.item(), 4)

    def test_no_grad_identity_paths(self):
        x = b.tensor([2., 3.], requires_grad=True)
        with b.no_grad():
            copies = (x[:], x.view(2), x.squeeze(), x.expand(2), x.permute(0), x**1)
        for copy in copies:
            self.assertFalse(copy.requires_grad)
            self.assertEqual(copy.tolist(), x.tolist())
        sum(copies, x).sum().backward()
        self.assertEqual(x.grad.tolist(), [1., 1.])
        with b.no_grad():
            x.copy_([4., 5.])
        for copy in copies:
            self.assertEqual(copy.tolist(), [2., 3.])

    def test_identity_gradients(self):
        x = b.tensor([2., 3.], requires_grad=True)
        views = (x[:], x.view(2), x.squeeze(), x.expand(2), x.permute(0), x**1)
        for view in views:
            view.retain_grad()
        sum(views, x).sum().backward()
        self.assertEqual(x.grad.tolist(), [7., 7.])
        for view in views:
            self.assertEqual(view.grad.tolist(), [1., 1.])
        source = x.detach()
        snapshot = source[:]
        source.copy_([4., 5.])
        self.assertEqual(snapshot.tolist(), [2., 3.])

    def test_clamp_ties(self):
        x = b.tensor([-2., -1., 0., 1., 2.], requires_grad=True)
        y = x.clamp(-1., 1.)
        self.assertEqual(y.tolist(), [-1., -1., 0., 1., 1.])
        y.sum().backward()
        self.assertEqual(x.grad.tolist(), [0., 1., 1., 1., 0.])
        self.assertEqual(y.tolist(), x.detach().clamp(-1., 1.).tolist())

    def test_failed_arithmetic(self):
        x = b.tensor(0., requires_grad=True)
        x.grad = b.tensor(17.)
        with self.assertRaisesRegex(ValueError, "rejected"):
            x.sqrt().backward()
        self.assertEqual(x.grad.item(), 17)
        for fn in (lambda: b.tensor(math.inf), lambda: b.tensor([1, math.nan]),
                   lambda: b.tensor([[1], []]), lambda: b.tensor([]), lambda: b.ones(4097),
                   lambda: b.ones(3, 2) + b.ones(4), lambda: b.ones(3, 2) @ b.ones(1),
                   lambda: b.tensor([1, 2]).sum(1), lambda: x.reshape(1, 2),
                   lambda: x.reshape(-1, -1), lambda: x.expand(0), lambda: x.log().item(),
                   lambda: (x/x).item(), lambda: (x*2).requires_grad_(False),
                   lambda: F.cross_entropy(b.ones(2, 3), [0, 3]),
                   lambda: F.cross_entropy(b.ones(2, 3), [0, 1.5])):
            with self.assertRaises(ValueError):
                fn()

    def test_routing(self):
        x = b.randn(2, 3, 4, requires_grad=True)
        y = x.transpose(1, 2)[[1, 1, 0]][:, :, ::-1]
        self.assertEqual(y.shape, (3, 4, 3))
        y.sum().backward()
        self.assertEqual(x.grad.tolist(), [[[1]*4]*3, [[2]*4]*3])
        self.assertEqual(b.stack([x, x], 2).shape, (2, 3, 2, 4))
        self.assertEqual(b.cat([x, x], -1).shape, (2, 3, 8))
        self.assertEqual(x.mean((0, 2)).shape, (3,))
        for fn in (lambda: x.index_select(1, [3]), lambda: x[[1.5]],
                   lambda: x[1:1], lambda: x[:, ..., ...], lambda: x.permute(0, 1, 1),
                   lambda: x.sum((0, -3)), lambda: x.expand(1, 3, 4),
                   lambda: b.zeros(1, 1, 1, 1, 1, 1, 1, 1, 1),
                   lambda: b.tensor([[1], 2]), lambda: b.tensor([1, [2]]),
                   lambda: b.cat([x, x.T], 0), lambda: x.gather(1, [[0, 1]])):
            with self.assertRaises(ValueError):
                fn()

    def test_embedding(self):
        embed = nn.Embedding(5, 4, padding_idx=-1)
        self.assertEqual(embed.weight[4].tolist(), [0]*4)
        embed([[1, 4], [1, 0]]).sum().backward()
        self.assertEqual(embed.weight.grad.tolist(), [[1]*4, [2]*4] + [[0]*4]*3)
        with self.assertRaises(ValueError):
            embed([-1])
        with self.assertRaises(ValueError):
            embed(b.tensor(2, requires_grad=True))

    def test_repeated_row_selection(self):
        weights = nn.Parameter(b.arange(12).reshape(3, 4))
        for ids in ([1, 2], [2, 0, 2, 1], [0, 1, 0, 0]):
            weights.grad = None
            out = F.embedding(ids, weights)
            expected = [list(range(4*i, 4*i+4)) for i in ids]
            self.assertEqual(out.tolist(), expected)
            self.assertEqual(weights[[i-3 for i in ids]].tolist(), expected)
            out.sum().backward()
            self.assertEqual(weights.grad.tolist(), [[ids.count(i)]*4 for i in range(3)])

    def test_deep_graph(self):
        x = b.tensor(3, requires_grad=True)
        z = x
        for _ in range(4095):
            z = -z
        with self.assertRaisesRegex(ValueError, "4,096"):
            (-z).backward()
        z.backward()
        self.assertEqual(x.grad.item(), -1)
        self.assertEqual(z.item(), -3)


class Training(TestCase):
    def test_module_tree(self):
        shared = nn.Linear(2, 2)
        m = nn.Sequential(shared, nn.Tanh(), shared, nn.Dropout(.5))
        self.assertEqual(list(m.named_parameters()), [("0.weight", shared.weight), ("0.bias", shared.bias)])
        self.assertEqual(len(m), 4)
        self.assertIs(m[-2], shared)
        self.assertEqual(len(m[:2]), 2)
        m.register_buffer("diagnostic", b.tensor(5), persistent=False)
        m.register_buffer("shift", b.tensor(2))
        self.assertEqual(set(m.state_dict()), {"0.weight", "0.bias", "shift"})
        self.assertTrue(all(not obj.training for obj in m.eval().modules()))
        x = b.ones(3, 2)
        self.assertIs(m[-1](x), x)
        m.train()
        b.manual_seed(0)
        a = m[-1](x)
        b.manual_seed(0)
        self.assertEqual(a.tolist(), m[-1](x).tolist())
        self.assertEqual(set(a.flatten().tolist()), {0, 2})
        new = m.state_dict()
        new["0.weight"] = b.zeros(2, 2)
        new["0.bias"] = b.ones(3)
        old = shared.weight.tolist()
        with self.assertRaisesRegex(ValueError, "shape"):
            m.load_state_dict(new)
        self.assertEqual(shared.weight.tolist(), old)
        status = m.load_state_dict({"0.weight": new["0.weight"]}, strict=False)
        self.assertEqual(shared.weight.tolist(), [[0, 0], [0, 0]])
        self.assertEqual(set(status.missing_keys), {"0.bias", "shift"})

    def test_registered_assignments(self):
        net = nn.Module()
        net.layer = nn.Linear(2, 1)
        net.register_buffer("shift", b.zeros(1))
        original = net.layer.weight
        with self.assertRaisesRegex(TypeError, "Parameter"):
            net.layer.weight = original.detach()
        with self.assertRaisesRegex(TypeError, "Module"):
            net.layer = b.ones(2)
        with self.assertRaisesRegex(ValueError, "buffers"):
            net.shift = nn.Parameter([3.])
        self.assertIs(net.layer.weight, original)
        self.assertEqual(net.shift.item(), 0.)
        net.layer.weight = nn.Parameter([[1., 2.]])
        net.layer.bias = None
        net.shift = b.ones(1)
        self.assertEqual(set(net.state_dict()), {"layer.weight", "shift"})
        self.assertEqual(net.layer([2., 3.]).item(), 8.)

    def test_optimizer_atomicity(self):
        p = nn.Parameter([1, 2])
        q = nn.Parameter([3])
        opt = b.optim.SGD([p, q], lr=2**200)
        p.grad, q.grad = b.ones(2), b.tensor([2**500])
        with self.assertRaisesRegex(ValueError, "rejected"):
            opt.step()
        self.assertEqual((p.tolist(), q.tolist()), ([1, 2], [3]))
        self.assertFalse(opt.state)
        opt.lr = .25
        q.grad = None
        opt.step()
        self.assertEqual(p.tolist(), [.75, 1.75])
        self.assertEqual(q.tolist(), [3])
        self.assertNotIn(q, opt.state)
        opt.zero_grad(set_to_none=False)
        self.assertEqual(p.grad.tolist(), [0, 0])
        self.assertIsNone(q.grad)
        opt.zero_grad()
        self.assertIsNone(p.grad)
        with self.assertRaises(ValueError):
            b.optim.Adam([p, p])
        with self.assertRaises(ValueError):
            b.optim.Adam([p + p])
        with patch("boros.optim.invoke", return_value=b"") as call:
            opt.step()
            call.assert_not_called()

    def test_resume(self):
        p = nn.Parameter([1., 0.5])
        q = nn.Parameter([2.])
        opt = b.optim.AdamW(lr=.03).bind([p, q])
        p.grad = b.ones(2)
        opt.step()
        first = opt.state_dict()
        q.grad = b.ones(1)
        opt.step()
        self.assertEqual(opt.state[p]["step"], 2)
        self.assertEqual(opt.state[q]["step"], 1)
        self.assertEqual(first["state"][0]["step"], 1)
        opt.load_state_dict(first)
        self.assertNotIn(q, opt.state)
        self.assertEqual(opt.state[p]["step"], 1)
        first["state"][0]["exp_avg_sq"] = b.tensor([-1., 0.])
        with self.assertRaisesRegex(ValueError, "negative"):
            opt.load_state_dict(first)
        self.assertTrue(all(v >= 0 for v in opt.state[p]["exp_avg_sq"].tolist()))
        m = nn.Sequential(nn.Linear(2, 1))
        loss = m(b.ones(2))
        loss.backward(retain_graph=True)
        b.optim.SGD(m.parameters()).step()
        with self.assertRaisesRegex(RuntimeError, "changed"):
            loss.backward()

    def test_xor(self):
        b.manual_seed(13)
        net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))
        opt = b.optim.AdamW(net.parameters(), lr=.05)
        x = b.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
        y = [0, 1, 1, 0]
        for _ in range(60):
            opt.zero_grad()
            loss = F.cross_entropy(net(x), y)
            loss.backward()
            opt.step()
        with b.no_grad():
            pred = net.eval()(x)
            self.assertEqual(pred.argmax(1).tolist(), y)
            self.assertLess(F.cross_entropy(pred, y).item(), .005)


if __name__ == "__main__":
    main()
