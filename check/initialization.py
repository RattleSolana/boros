#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Initialization, leaf identity and checkpointed host randomness without PyTorch."""

import math
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import boros as b
from boros import nn
from boros.nn import init
from boros.tensor import _RNG


class Initialization(TestCase):
    def setUp(self):
        b.manual_seed(241)

    def test_leaf_identity_and_old_graph(self):
        p = nn.Parameter([2., 3.])
        optimizer = b.optim.SGD([p], lr=.25)
        before = p.square().sum()
        snapshot = p.detach()
        p.grad = gradient = b.ones(2)
        self.assertIs(init.constant_(p, -.5), p)
        self.assertIs(optimizer.param_groups[0]["params"][0], p)
        self.assertTrue(p.is_leaf and p.requires_grad and b.is_grad_enabled())
        self.assertIs(p.grad, gradient)
        self.assertEqual(p.tolist(), [-.5, -.5])
        self.assertEqual(snapshot.tolist(), [2., 3.])
        self.assertEqual(before.item(), 13.)
        with self.assertRaisesRegex(RuntimeError, "changed"):
            before.backward()
        self.assertIs(p.grad, gradient)
        optimizer.zero_grad()
        p.square().sum().backward()
        optimizer.step()
        self.assertEqual(p.tolist(), [-.25, -.25])

    def test_no_grad_and_detached_leaves(self):
        p = nn.Parameter(3., requires_grad=False)
        with b.no_grad():
            self.assertIs(init.zeros_(p), p)
            self.assertEqual(p.item(), 0.)
            self.assertFalse(b.is_grad_enabled())
            with b.enable_grad():
                self.assertIs(init.ones_(p), p)
                self.assertEqual(p.item(), 1.)
                self.assertTrue(b.is_grad_enabled())
            self.assertFalse(b.is_grad_enabled())
        self.assertTrue(b.is_grad_enabled())
        self.assertFalse(p.requires_grad)
        q = b.zeros(2, 3, requires_grad=True)
        self.assertIs(init.uniform_(q, .75, .75), q)
        self.assertTrue(q.is_leaf and q.requires_grad)
        self.assertEqual(q.tolist(), [[.75]*3]*2)
        self.assertIs(init.normal_(q, -2., 0.), q)
        self.assertEqual(q.tolist(), [[-2.]*3]*2)

    def test_apply(self):
        first = nn.Linear(2, 3)
        last = nn.Linear(3, 1, bias=False)
        activation = nn.Tanh()
        block = nn.Sequential(first, activation)
        net = nn.Sequential(block, first, last)
        seen = []

        def setup(layer):
            seen.append(layer)
            if isinstance(layer, nn.Linear):
                init.ones_(layer.weight)
                if layer.bias is not None:
                    init.zeros_(layer.bias)

        self.assertIs(net.apply(setup), net)
        self.assertEqual(seen, [first, activation, block, last, net])
        self.assertEqual(first.weight.tolist(), [[1., 1.]]*3)
        self.assertEqual(first.bias.tolist(), [0.]*3)
        self.assertEqual(last.weight.tolist(), [[1.]*3])
        with self.assertRaises(ValueError):
            net.apply(None)
        root = nn.Identity()
        for _ in range(1100):
            root = nn.Sequential(root)
        seen.clear()
        root.apply(seen.append)
        self.assertEqual(len(seen), 1101)

    def test_eye_and_dirac(self):
        w = b.ones(2, 4)
        self.assertIs(init.eye_(w), w)
        self.assertEqual(w.tolist(), [[1, 0, 0, 0], [0, 1, 0, 0]])
        self.assertEqual(init.eye_(b.ones(3, 2)).tolist(), [[1, 0], [0, 1], [0, 0]])
        taps = b.ones(4, 1, 4)
        self.assertIs(init.dirac_(taps, 2), taps)
        self.assertEqual(taps.tolist(), [[[0, 0, 1, 0]], [[0]*4]]*2)
        kernel = init.dirac_(b.ones(4, 3, 2, 3, 4), groups=2)
        flat = memoryview(kernel._node.read()).cast("d")
        self.assertEqual([i for i, v in enumerate(flat) if v], [18, 114, 162, 258])
        for layer, shape in [(nn.Conv1d(4, 4, 3, groups=2, padding=1, bias=False), (2, 4, 5)),
                             (nn.Conv2d(4, 4, 3, groups=2, padding=1, bias=False), (1, 4, 3, 5))]:
            x = b.randn(shape)
            init.dirac_(layer.weight, groups=layer.groups)
            self.assertEqual(layer(x).tolist(), x.tolist())

    def test_gain(self):
        for name in ("linear", "sigmoid", "conv1d", "conv2d", "conv3d",
                     "conv_transpose1d", "conv_transpose2d", "conv_transpose3d"):
            self.assertEqual(init.calculate_gain(name), 1.)
        self.assertEqual(init.calculate_gain("tanh"), 5/3)
        self.assertEqual(init.calculate_gain("selu"), .75)
        self.assertEqual(init.calculate_gain("relu"), math.sqrt(2))
        self.assertEqual(init.calculate_gain("leaky_relu"), math.sqrt(2/1.0001))
        self.assertEqual(init.calculate_gain("leaky_relu", -.5), math.sqrt(2/1.25))
        for args in (("unsupported",), ("leaky_relu", True), ("leaky_relu", math.inf), (None,)):
            with self.assertRaises(ValueError):
                init.calculate_gain(*args)

    def test_host_stream_and_spatial_fans(self):
        reference = Random(241)
        p = nn.Parameter(b.zeros(4, 2, 3, 2))
        fan_in, fan_out = 12, 24
        for fn, kwargs, std in [
            (init.xavier_uniform_, dict(gain=1.5), 1.5*math.sqrt(2/(fan_in+fan_out))),
            (init.xavier_normal_, {}, math.sqrt(2/(fan_in+fan_out))),
            (init.kaiming_uniform_, dict(a=.5), math.sqrt(2/1.25)/math.sqrt(fan_in)),
            (init.kaiming_normal_, dict(mode="fan_out", nonlinearity="relu"),
             math.sqrt(2)/math.sqrt(fan_out)),
        ]:
            if fn in (init.xavier_uniform_, init.kaiming_uniform_):
                bound = math.sqrt(3) * std
                expected = [reference.uniform(-bound, bound) for _ in range(p.numel())]
            else:
                expected = [reference.gauss(0, std) for _ in range(p.numel())]
            self.assertIs(fn(p, **kwargs), p)
            self.assertEqual(list(memoryview(p._node.read()).cast("d")), expected)
            self.assertEqual(_RNG.getstate(), reference.getstate())

    def test_seed_and_private_generator(self):
        p = b.zeros(3, 2731)  # An odd number of draws spanning two blocks.
        host = _RNG.getstate()
        private = Random(241)
        self.assertIs(init.normal_(p, generator=private), p)
        self.assertEqual(_RNG.getstate(), host)
        self.assertEqual(p._node.read(), b.randn(p.shape)._node.read())
        self.assertEqual(_RNG.getstate(), private.getstate())
        b.manual_seed(42)
        init.uniform_(p)
        b.manual_seed(42)
        self.assertEqual(p._node.read(), b.rand(p.shape)._node.read())
        init.kaiming_normal_(p, generator=private)
        b.manual_seed(241)
        b.randn(p.shape)
        q = init.kaiming_normal_(b.zeros(p.shape))
        self.assertEqual(p._node.read(), q._node.read())

    def test_rejected_inputs_do_not_mutate(self):
        p = nn.Parameter(b.ones(2, 3))
        detached = b.zeros(2)
        with b.no_grad():
            expression = p + 2
        original = p._node
        state = _RNG.getstate()
        for fn, args in [
            (init.constant_, (p, math.inf)), (init.constant_, (p, True)),
            (init.ones_, (b.tensor([True]),)), (init.zeros_, ([1.],)),
            (init.uniform_, (p, 2., 1.)), (init.normal_, (p, 0., -.1)),
            (init.normal_, (p, math.nan)), (init.normal_, (p, 0., 1., object())),
            (init.normal_, (p, 2.**501)), (init.uniform_, (p, "0")),
            (init.xavier_normal_, (p, -.2)), (init.xavier_uniform_, (p, math.nan)),
            (init.kaiming_uniform_, (p, False)), (init.kaiming_normal_, (p, 0, "wrong")),
            (init.kaiming_normal_, (p, 0, "fan_out", "unknown")),
            (init.eye_, (detached,)), (init.dirac_, (p,)), (init.dirac_, (b.ones(3, 2, 1), 2)),
            (init.dirac_, (b.ones(4, 1, 5), True)), (init.dirac_, (b.ones(4, 1, 5), 0)),
            (init.xavier_normal_, (detached,)), (init.kaiming_uniform_, (detached,)),
            (init.uniform_, (expression,)), (init.eye_, (p.clone(),)), (init.ones_, (p.T,)),
        ]:
            with self.subTest(fn=fn), self.assertRaises(ValueError):
                fn(*args)
            self.assertIs(p._node, original)
            self.assertFalse(original.replaced)
            self.assertEqual(_RNG.getstate(), state)
            self.assertTrue(b.is_grad_enabled())
        self.assertEqual(expression.tolist(), [[3.]*3]*2)

    def test_rejected_draw_restores_generator_and_leaf(self):
        p = nn.Parameter(b.zeros(3, 2731))
        original = p._node
        rng = Random(1)
        prior = rng.getstate()
        with self.assertRaisesRegex(ValueError, "bounds"):
            init.normal_(p, std=2.**500, generator=rng)
        self.assertEqual(rng.getstate(), prior)
        b.randn(1)  # Save a nonempty Gaussian cache.
        state = _RNG.getstate()
        draw = _RNG.gauss
        count = 0

        def invalid_last(mean, std):
            nonlocal count
            self.assertFalse(b.is_grad_enabled())
            count += 1
            value = draw(mean, std)
            return value if count < p.numel() else math.nan

        with patch.object(_RNG, "gauss", invalid_last), self.assertRaisesRegex(ValueError, "bounds"):
            init.normal_(p)
        self.assertEqual(count, p.numel())
        self.assertEqual(_RNG.getstate(), state)
        self.assertIs(p._node, original)
        self.assertFalse(original.replaced)
        self.assertTrue(b.is_grad_enabled())

    def test_checkpoint_rng_and_replay(self):
        def build():
            model = nn.Linear(3, 1)
            return model, b.optim.AdamW(model.parameters())

        def initialize_and_train(model, opt, verify=None):
            init.normal_(model.weight, .2, .3)
            init.uniform_(model.bias, -.1, .1)
            x = b.randn(4, 3)
            loss = nn.functional.dropout(model(x), p=.25).square().mean()
            return opt.run(loss, verify=verify)

        model, opt = build()
        init.normal_(model.weight)
        self.assertIsNotNone(_RNG.getstate()[2])
        with TemporaryDirectory() as temp:
            path = Path(temp)/"checkpoint"
            head = b.save_checkpoint(path, model, opt)
            run = initialize_and_train(model, opt)
            next_draw = b.randn(3)
            clone, other = build()
            b.load_checkpoint(path, clone, other, expect=head)
            initialize_and_train(clone, other, verify=run)
            self.assertEqual(b.randn(3).tolist(), next_draw.tolist())
            for p, q in zip(model.parameters(), clone.parameters(), strict=True):
                self.assertEqual(p._node.read(), q._node.read())
                self.assertEqual(opt._states[p], other._states[q])


if __name__ == "__main__":
    main()
