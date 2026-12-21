#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Installed-wheel tests for image operators, batch statistics and data order."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boros as b
from boros import nn
from boros.nn import functional as F
from boros.utils.data import DataLoader, Subset, TensorDataset, random_split


class Images(TestCase):
    def test_patch_gradient(self):
        x = b.tensor([[[[1, 2, 3], [4, 5, 6], [7, 8, 9]]]], requires_grad=True)
        w = b.ones(1, 1, 2, 2, requires_grad=True)
        y = F.conv2d(x, w)
        self.assertEqual(y.tolist(), [[[[12, 16], [24, 28]]]])
        y.sum().backward()
        self.assertEqual(w.grad.tolist(), y.tolist())
        self.assertEqual(x.grad.tolist(), [[[[1, 2, 1], [2, 4, 2], [1, 2, 1]]]])
        patches = nn.Unfold(2)(x)
        self.assertEqual(patches.shape, (1, 4, 4))
        self.assertEqual(nn.Fold(3, 2)(patches).tolist(), (x*x.grad).tolist())

    def test_pool(self):
        x = b.tensor([[[-2, -2], [-2, -5]]], requires_grad=True)
        y, ids = nn.MaxPool2d(2, 1, 1, return_indices=True)(x)
        self.assertEqual(ids.tolist(), [[[0, 0, 1], [0, 0, 1], [2, 2, 3]]])
        self.assertEqual(y.tolist(), [[[-2]*3, [-2]*3, [-2, -2, -5]]])
        y.sum().backward()
        self.assertEqual(x.grad.tolist(), [[[4, 2], [2, 1]]])
        self.assertEqual(nn.AvgPool2d(2)(x).item(), -2.75)
        self.assertEqual(nn.AdaptiveAvgPool2d((1, None))(x).tolist(), [[[-2, -3.5]]])

    def test_depthwise(self):
        x = b.tensor([[[2, 3]], [[-2, -3]]], requires_grad=True)
        w = b.tensor([[[[2]]], [[[4]]]], requires_grad=True)
        y = F.conv2d(x, w, groups=2)
        self.assertEqual(y.tolist(), [[[4, 6]], [[-8, -12]]])
        y.sum().backward()
        self.assertEqual(x.grad.tolist(), [[[2, 2]], [[4, 4]]])
        self.assertEqual(w.grad.tolist(), [[[[5]]], [[[-5]]]])

    def test_padded_boundaries(self):
        for mode, value, counts in (("reflect", 27, [[1, 2], [2, 4]]),
                                    ("circular", 27, [[1, 2], [2, 4]]),
                                    ("replicate", 18, [[4, 2], [2, 1]])):
            layer = nn.Conv2d(1, 1, 3, bias=False, padding=1, padding_mode=mode)
            layer.load_state_dict({"weight": b.ones(1, 1, 3, 3)})
            x = b.tensor([[[1, 2], [3, 4]]], requires_grad=True)
            corner = layer(x)[0, 0, 0]
            corner.backward()
            self.assertEqual(corner.item(), value)
            self.assertEqual(x.grad.tolist(), [counts])

    def test_reject(self):
        x = b.ones(1, 2, 4, 4)
        for fn in (lambda: nn.Conv2d(3, 4, 2, groups=2),
                   lambda: nn.Conv2d(1, 1, 2, 2, padding="same"),
                   lambda: nn.Conv2d(1, 1, 3, device="cuda"),
                   lambda: nn.Conv2d(1, 1, 3, padding_mode="unknown"),
                   lambda: nn.Conv2d(2, 1, 3, padding=(4, 0), padding_mode="reflect")(x),
                   lambda: F.conv2d(x, b.ones(1, 1, 1, 1)),
                   lambda: F.conv2d(x, b.ones(1, 2, 1, 1), padding=2000),
                   lambda: F.max_pool2d(x, 3, padding=2),
                   lambda: F.avg_pool2d(x, 2, divisor_override=0),
                   lambda: F.fold(b.ones(1, 4, 8), 4, 2),
                   lambda: F.unfold(x, 5),
                   lambda: F.group_norm(x, 3),
                   lambda: nn.BatchNorm2d(2)(b.ones(1, 2, 1, 1))):
            with self.assertRaises(ValueError):
                fn()

    def test_rms_norm(self):
        x = b.tensor([[3., 4.], [0., 0.]], requires_grad=True)
        layer = nn.RMSNorm(2, device="cpu", dtype=b.float64)
        self.assertEqual(layer.normalized_shape, (2,))
        self.assertEqual(layer.weight.tolist(), [1., 1.])
        self.assertEqual(list(layer.state_dict()), ["weight"])
        out = layer(x)
        out.sum().backward()
        self.assertEqual(out.tolist()[1], [0., 0.])
        self.assertEqual(x.grad.tolist()[1], [2.**26]*2)
        self.assertEqual(layer.weight.grad.tolist(), out.tolist()[0])
        self.assertEqual(F.rms_norm(b.tensor([2.]), 1, eps=0.).item(), 1.)
        nn.init.zeros_(layer.weight)
        self.assertEqual(layer(x).sum().item(), 0.)
        layer.reset_parameters()
        self.assertEqual(layer.weight.tolist(), [1., 1.])
        fixed = nn.RMSNorm((2, 2), eps=1., elementwise_affine=False)
        self.assertFalse(list(fixed.parameters()))
        self.assertEqual(fixed(x).tolist(), (x / (1. + x.square().mean()).sqrt()).tolist())

        for bad in ((), False, 0, 1.5, (2, True), (2, 0), (1,)*9):
            with self.assertRaises(ValueError):
                nn.RMSNorm(bad)
        for eps in (-1., True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                F.rms_norm(x, (2,), eps=eps)
        with self.assertRaisesRegex(ValueError, "trailing"):
            nn.RMSNorm(3)(x)
        with self.assertRaisesRegex(ValueError, "weight"):
            F.rms_norm(x, (2,), b.ones(1, 2))
        with self.assertRaises(ValueError):
            F.rms_norm(x, (2,), eps=0).tolist()

    def test_rms_resume(self):
        def model(eps):
            layer = nn.RMSNorm((3, 2), eps=eps)
            return layer, b.optim.Adam(layer.parameters(), lr=.03)

        x = b.arange(12).reshape(2, 3, 2) / 10
        norm, opt = model(.01)
        opt.run(norm(x).square().mean(), repeat=3)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "scale.safetensors"
            head = b.save_checkpoint(path, norm, opt)
            with self.assertRaisesRegex(ValueError, "structure"):
                b.load_checkpoint(path, *model(None), expect=head)
            other, step = model(.01)
            b.load_checkpoint(path, other, step, expect=head)
            self.assertEqual(opt.run(norm(x).square().mean(), repeat=4),
                             step.run(other(x).square().mean(), repeat=4))

    def test_stats(self):
        layer = nn.BatchNorm1d(1, momentum=None, affine=False)
        layer(b.tensor([[1], [3]]))
        self.assertEqual(layer.running_mean.item(), 2)
        self.assertEqual(layer.running_var.item(), 2)
        layer(b.tensor([[2], [6]]))
        self.assertEqual(layer.running_mean.item(), 3)
        self.assertEqual(layer.running_var.item(), 5)
        self.assertEqual(layer.eval()(b.tensor([[3]])).item(), 0)
        self.assertEqual(layer.num_batches_tracked.item(), 2)
        with (
            patch("boros._graph.invoke", side_effect=ValueError("failed forward")),
            self.assertRaisesRegex(ValueError, "failed forward"),
        ):
            layer.train()(b.ones(2, 1))
        self.assertEqual(layer.running_mean.item(), 3)
        self.assertEqual(layer.running_var.item(), 5)
        self.assertEqual(layer.num_batches_tracked.item(), 2)
        layer.reset_running_stats()
        self.assertEqual(layer.running_mean.item(), 0)
        self.assertEqual(layer.running_var.item(), 1)
        self.assertEqual(layer.num_batches_tracked.item(), 0)

    def test_resume(self):
        def make(padding=1, mode="zeros"):
            m = nn.Sequential(nn.Conv2d(1, 2, 3, padding=padding, padding_mode=mode), nn.BatchNorm2d(2),
                              nn.ReLU(), nn.Dropout(.3), nn.AdaptiveAvgPool2d(1))
            return m, b.optim.Adam(m.parameters())

        def step(m, opt):
            opt.zero_grad()
            loss = m(b.randn(4, 1, 4, 5)).square().mean()
            loss.backward()
            opt.step()
            return loss.item()

        with TemporaryDirectory() as tmp:
            first = Path(tmp) / "state"
            original = make()
            step(*original)
            head = b.save_checkpoint(first, *original)
            losses = [step(*original) for _ in range(3)]
            expected = b.save_checkpoint(Path(tmp) / "expected", *original)
            other = make()
            b.load_checkpoint(first, *other, expect=head)
            self.assertEqual([step(*other) for _ in range(3)], losses)
            self.assertEqual(b.save_checkpoint(Path(tmp) / "resumed", *other), expected)
            with self.assertRaises(ValueError):
                b.load_checkpoint(first, *make(0), expect=head)
            with self.assertRaises(ValueError):
                b.load_checkpoint(first, *make(mode="circular"), expect=head)


class Batches(TestCase):
    def test_iteration(self):
        x = b.tensor([[1., 2.], [3., 4.]], requires_grad=True)
        first, second = x
        (first + 2*second).sum().backward()
        self.assertEqual(x.grad.tolist(), [[1., 1.], [2., 2.]])
        self.assertEqual([row.tolist() for row in x > 2], [[False, False], [True, True]])
        dataset = TensorDataset(x, b.tensor([0, 1]))
        self.assertEqual([(r.tolist(), y.item()) for r, y in dataset],
                         [([1., 2.], 0.), ([3., 4.], 1.)])
        for scalar in (b.tensor(1.), b.tensor(True)):
            with self.assertRaises(TypeError):
                iter(scalar)

    def test_shuffle_and_resume(self):
        x = b.tensor(range(23))
        d = TensorDataset(x, x.square())
        loader = DataLoader(d, batch_size=5, shuffle=True, seed=51)
        self.assertEqual(len(loader), 5)
        batches = [t.tolist() for t, _ in loader]
        self.assertEqual(sorted(sum(batches, [])), list(range(23)))
        self.assertEqual([t.tolist() for t, _ in loader.iter_epoch(0, start_batch=2)],
                         batches[2:])
        self.assertNotEqual([t.tolist() for t, _ in loader], batches)
        for t, y in loader:
            self.assertEqual(t.square().tolist(), y.tolist())
        self.assertEqual(len(DataLoader(d, batch_size=5, drop_last=True)), 4)
        self.assertEqual(len(DataLoader(d, batch_size=24, drop_last=True)), 0)
        a, c = random_split(d, [15, 8], seed=7)
        self.assertFalse(set(a.indices) & set(c.indices))
        self.assertEqual(sorted(a.indices+c.indices), list(range(23)))

    def test_structured_batches(self):
        samples = [{"a": b.ones(3), "b": (1, "x")} for _ in range(2)]
        z = next(iter(DataLoader(samples, 2)))
        self.assertEqual(z["a"].shape, (2, 3))
        self.assertEqual(z["b"][0].tolist(), [1, 1])
        self.assertEqual(z["b"][1], ["x", "x"])
        self.assertEqual(list(DataLoader(range(5), 3, collate_fn=sum)), [3, 7])
        x = b.tensor([2, 3, 4], requires_grad=True)
        [(t,)] = DataLoader(Subset(TensorDataset(x), [2, 1, 2]), 3)
        t.sum().backward()
        self.assertEqual(x.grad.tolist(), [0, 1, 2])

    def test_reject(self):
        with self.assertRaises(ValueError):
            DataLoader([], num_workers=1)
        with self.assertRaises(ValueError):
            DataLoader([], batch_size=0)
        with self.assertRaises(ValueError):
            TensorDataset(b.zeros(2), b.ones(1))
        with self.assertRaises(ValueError):
            DataLoader(range(3)).iter_epoch(0, start_batch=4)


if __name__ == "__main__":
    main()
