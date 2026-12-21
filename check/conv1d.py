#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Signal filters, pooling, repeated-edge gradients and numerical continuation."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main

if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boros as b
from boros import nn
from boros.nn import functional as F


class Signals(TestCase):
    def test_dilated_cross_correlation(self):
        x = b.tensor([[1, 2, 3, 4, 5]], requires_grad=True)
        w = b.tensor([[[2, -1]]], requires_grad=True)
        bias = b.tensor([.5], requires_grad=True)
        y = F.conv1d(x, w, bias, stride=(2,), padding=(1,), dilation=2)
        self.assertEqual(y.tolist(), [[-1.5, .5, 8.5]])
        y.backward([[1, -2, 3]])
        self.assertEqual(x.grad.tolist(), [[0, -5, 0, 8, 0]])
        self.assertEqual(w.grad.tolist(), [[[8, -6]]])
        self.assertEqual(bias.grad.tolist(), [2])

    def test_depthwise_multiplier(self):
        layer = nn.Conv1d(2, 4, (1,), groups=2, bias=False)
        self.assertEqual(layer.weight.shape, (4, 1, 1))
        self.assertIsNone(layer.bias)
        layer.load_state_dict({"weight": [[[1]], [[2]], [[-1]], [[3]]]})
        x = b.tensor([[[1, 2, 3], [4, 5, 6]]], requires_grad=True)
        y = layer(x)
        self.assertEqual(y.tolist(), [[[1, 2, 3], [2, 4, 6], [-4, -5, -6], [12, 15, 18]]])
        y.sum().backward()
        self.assertEqual(x.grad.tolist(), [[[3, 3, 3], [2, 2, 2]]])
        self.assertEqual(layer.weight.grad.tolist(), [[[6]], [[6]], [[15]], [[15]]])

    def test_boundaries(self):
        for mode, output, gradient in (
            ("zeros", [3, 6, 5], [2, 3, 2]), ("reflect", [5, 6, 7], [2, 5, 2]),
            ("replicate", [4, 6, 8], [3, 3, 3]), ("circular", [6, 6, 6], [3, 3, 3]),
        ):
            with self.subTest(mode=mode):
                layer = nn.Conv1d(1, 1, 3, padding="same", bias=False, padding_mode=mode)
                layer.load_state_dict({"weight": b.ones(1, 1, 3)})
                x = b.tensor([[1, 2, 3]], requires_grad=True)
                y = layer(x)
                self.assertEqual(y.tolist(), [output])
                y.sum().backward()
                self.assertEqual(x.grad.tolist(), [gradient])

    def test_maximum_ties(self):
        x = b.tensor([[-2, -2, -5, -3]], requires_grad=True)
        y, indices = nn.MaxPool1d(3, stride=1, padding=1, return_indices=True)(x)
        self.assertEqual(y.tolist(), [[-2, -2, -2, -3]])
        self.assertEqual(indices.tolist(), [[0, 0, 1, 3]])
        self.assertFalse(indices.requires_grad)
        y.sum().backward()
        self.assertEqual(x.grad.tolist(), [[2, 1, 0, 1]])

    def test_average_windows(self):
        x = b.tensor([[2, 4, 6, 8]])
        self.assertEqual(F.avg_pool1d(x, 3, 2, 1, True).tolist(), [[2, 6, 4]])
        self.assertEqual(nn.AvgPool1d(3, 2, 1, True, False)(x).tolist(), [[3, 6, 8]])
        z = b.tensor([[1, 2, 3, 4, 5]], requires_grad=True)
        out = nn.AdaptiveAvgPool1d((3,))(z)
        self.assertEqual(out.tolist(), [[1.5, 3, 4.5]])
        out.sum().backward()
        for got, expected in zip(z.grad.tolist()[0], [.5, 5/6, 1/3, 5/6, .5], strict=True):
            self.assertAlmostEqual(got, expected)

    def test_invalid_geometry(self):
        x, w = b.ones(1, 2, 4), b.ones(3, 2, 3)
        for fn in (
            lambda: nn.Conv1d(2, 3, 2, groups=2), lambda: nn.Conv1d(3, 4, 2, groups=2),
            lambda: nn.Conv1d(2, 3, (1, 2)), lambda: nn.Conv1d(2, 3, 2, stride=0),
            lambda: nn.Conv1d(2, 3, 2, padding="same", stride=2),
            lambda: nn.Conv1d(2, 3, 2, padding_mode="unknown"),
            lambda: nn.Conv1d(2, 3, 2, device="cuda"), lambda: nn.Conv1d(33, 1, 128),
            lambda: nn.Conv1d(2, 3, 2, padding=4, padding_mode="reflect")(x),
            lambda: nn.Conv1d(2, 3, 2, padding=5, padding_mode="circular")(x),
            lambda: nn.Conv1d(1, 1, 1, padding=1, padding_mode="replicate")(b.ones(1, 4096)),
            lambda: F.conv1d(x, w, b.ones(2)), lambda: F.conv1d(x, w, dilation=0),
            lambda: F.conv1d(x, b.ones(1, 2, 1, 1)), lambda: F.conv1d(x, w, padding="other"),
            lambda: F.conv1d(x, w, groups=2), lambda: F.conv1d(b.ones(4), w),
            lambda: F.conv1d(x > 0, w), lambda: F.max_pool1d(x, 2, padding=2),
            lambda: F.max_pool1d(b.ones(1, 1), 2, padding=1, dilation=2),
            lambda: F.avg_pool1d(x, 0), lambda: F.avg_pool1d(x, 2, ceil_mode=1),
            lambda: F.adaptive_avg_pool1d(x, 0), lambda: F.adaptive_avg_pool1d(x, (3, 1)),
            lambda: nn.MaxPool1d(2)(b.ones(1, 1, 2, 3)), lambda: nn.AvgPool1d(2, stride=-1),
        ):
            with self.assertRaises(ValueError):
                fn()


def model(*, mode="reflect", stride=1, ceil=False, include=False, outputs=3):
    return nn.Sequential(nn.Conv1d(2, 4, 3, stride, padding=1, groups=2, padding_mode=mode),
                         nn.Tanh(), nn.MaxPool1d(2, ceil_mode=ceil),
                         nn.AvgPool1d(3, 2, 1, count_include_pad=include),
                         nn.AdaptiveAvgPool1d(outputs), nn.Flatten(), nn.Linear(12, 2))


class Training(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        b.manual_seed(413)

    def test_weight_layout_and_checkpoint(self):
        def make(**options):
            net = model(**options)
            return net, b.optim.AdamW(net.parameters(), lr=.003)

        x = b.randn(4, 2, 17)

        def step(net, rule):
            rule.zero_grad()
            loss = F.cross_entropy(net(x), [0, 1, 1, 0])
            loss.backward()
            rule.step()
            return loss.item()

        net, rule = make()
        step(net, rule)
        weights = self.root/"filters.safetensors"
        digest = b.safetensors.save_model(net, weights)
        plain = b.safetensors.load_file(weights, expect=digest)
        self.assertEqual(plain["0.weight"].shape, (4, 1, 3))
        fresh = model()
        b.safetensors.load_model(fresh, weights, expect=digest)
        self.assertEqual(fresh(x).tolist(), net(x).tolist())
        saved = self.root/"training"
        head = b.save_checkpoint(saved, net, rule)
        expected = step(net, rule)
        final = b.save_checkpoint(self.root/"final", net, rule)
        restored = make()
        b.load_checkpoint(saved, *restored, expect=head)
        self.assertEqual(step(*restored), expected)
        self.assertEqual(b.save_checkpoint(self.root/"resumed", *restored), final)
        for mismatch in ({"mode": "replicate"}, {"stride": 2}, {"ceil": True},
                         {"include": True}, {"outputs": 4}):
            with self.assertRaisesRegex(ValueError, "structure"):
                b.load_checkpoint(saved, *make(**mismatch), expect=head)

    def test_numerical_replay(self):
        fast, eager = model(), model()
        eager.load_state_dict(fast.state_dict())
        strategy = b.optim.SGD(lr=.07, momentum=.8)
        a, z = strategy.bind(fast.parameters()), strategy.bind(eager.parameters())
        batches = [b.randn(3, 2, n) for n in (16, 19, 17)]
        run = a.run(F.cross_entropy(fast(x), [1, 0, 1]) for x in batches)
        path = self.root/"signal.bgraph"
        head = run.save(path)
        replay = b.GraphRun.load(path, expect=head)
        self.assertTrue(replay.verify())
        for x, value in zip(batches, replay.losses, strict=True):
            z.zero_grad()
            loss = F.cross_entropy(eager(x), [1, 0, 1])
            loss.backward()
            self.assertEqual(loss.item(), value)
            z.step()
        for p, q in zip(fast.parameters(), eager.parameters(), strict=True):
            self.assertEqual(p.tolist(), q.tolist())
            self.assertEqual(a.state[p]["momentum_buffer"].tolist(),
                             z.state[q]["momentum_buffer"].tolist())


if __name__ == "__main__":
    main()
