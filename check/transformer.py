#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Test sequence contracts on CPU without external ML packages."""

import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main

if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boros as b
from boros import nn
from boros.nn import functional as F


class Sequences(TestCase):
    def test_tensor_ops(self):
        x = b.arange(0, 10, 2, requires_grad=True)
        self.assertEqual([a.tolist() for a in x.chunk(3)], [[0, 2], [4, 6], [8]])
        self.assertEqual([a.tolist() for a in x.split([1, 4])], [[0], [2, 4, 6, 8]])
        self.assertEqual([a.item() for a in x.unbind()], x.tolist())
        self.assertEqual(b.arange(1, -.5, -.5).tolist(), [1, .5, 0])
        x.repeat_interleave([2, 0, 1, 1, 3]).sum().backward()
        self.assertEqual(x.grad.tolist(), [2, 0, 1, 1, 3])
        self.assertEqual(abs(b.tensor([0, -1, 2])).tolist(), [0, 1, 2])
        for invalid in (lambda: x.split(0), lambda: x.split([2, 2]),
                        lambda: x.repeat_interleave([1, 3]), lambda: b.arange(3, step=0)):
            with self.assertRaises(ValueError):
                invalid()

    def test_causality(self):
        b.manual_seed(19)
        t = nn.TransformerEncoderLayer(8, 2, 17, batch_first=True, norm_first=True)
        model = nn.TransformerEncoder(t, 2).eval()
        self.assertIsNot(model.layers[0].linear1.weight, model.layers[1].linear1.weight)
        prefix = b.randn(2, 3, 8)
        a = b.cat([prefix, b.randn(2, 2, 8)], dim=1)
        c = b.cat([prefix, b.randn(2, 2, 8)], dim=1)
        with b.no_grad():
            left = model(a, is_causal=True)
            right = model(c, mask=nn.Transformer.generate_square_subsequent_mask(5))
            self.assertEqual(left[:, :3].tolist(), right[:, :3].tolist())
            self.assertNotEqual(left[:, 3:].tolist(), right[:, 3:].tolist())
        z = b.randn(2, 5, 8, requires_grad=True)
        model(z, is_causal=True)[:, 2].square().sum().backward()
        self.assertEqual(z.grad[:, 3:].abs().sum().item(), 0)

    def test_attention_masks(self):
        q = b.randn(4, 8)
        attn = nn.MultiheadAttention(8, 2, batch_first=True)
        mask = b.tensor([False, False, True, True])
        projected, rows = attn(q, q, q, key_padding_mask=mask, average_attn_weights=False)
        self.assertEqual(projected.shape, q.shape)
        self.assertEqual(rows.shape, (2, 4, 4))
        self.assertEqual(rows[:, :, 2:].sum().item(), 0)
        self.assertIsNone(attn(q, q, q, need_weights=False)[1])
        with self.assertRaises(ValueError):
            attn(q, q, q, key_padding_mask=b.ones(4, 1))
        with self.assertRaises(ValueError):
            nn.MultiheadAttention(8, 3)

    def test_loss(self):
        logits = b.zeros(2, 3, 4, requires_grad=True)
        target = b.tensor([[0, -1, 2, 0], [1, 0, 2, -1]])
        criterion = nn.CrossEntropyLoss(weight=b.tensor([1, 2, 3]), ignore_index=-1)
        loss = criterion(logits, target)
        loss.backward()
        self.assertAlmostEqual(loss.item(), math.log(3))
        self.assertEqual(logits.grad[0, :, 1].tolist(), [0]*3)
        self.assertEqual(logits.grad[1, :, 3].tolist(), [0]*3)
        self.assertEqual(F.one_hot([[1, 2], [0, 2]]).shape, (2, 2, 3))
        ignored = [1, 1]
        self.assertEqual(F.cross_entropy(b.ones(2, 3), ignored, ignore_index=1,
                                         reduction="sum").item(), 0)
        with self.assertRaises(ValueError):
            F.cross_entropy(b.ones(2, 3), ignored, ignore_index=1)
        with self.assertRaises(ValueError):
            F.cross_entropy(logits, target, weight=b.ones(2), ignore_index=-1)
        with self.assertRaises(ValueError):
            F.one_hot([.5])

    def test_gradient_clipping(self):
        params = [nn.Parameter([1., 2.]), nn.Parameter([2.])]
        params[0].grad = b.tensor([3., -4.])
        grad = params[0].grad
        self.assertEqual(nn.utils.clip_grad_norm_(params, 1).item(), 5)
        self.assertAlmostEqual(grad[0].item(), 3/(5+1e-6))
        self.assertAlmostEqual(grad[1].item(), -4/(5+1e-6))
        nn.utils.clip_grad_value_(params, .1)
        self.assertEqual(grad.tolist(), [.1, -.1])
        self.assertIsNone(params[1].grad)
        params[1].grad = b.tensor([2.**499])
        with self.assertRaises(ValueError):
            nn.utils.clip_grad_norm_(params, 1)
        self.assertEqual(grad.tolist(), [.1, -.1])
        self.assertEqual(params[1].grad.item(), 2.**499)

    def test_restart(self):
        def setup(heads):
            net = nn.Transformer(8, heads, 1, 1, 16, batch_first=True)
            return net, b.optim.AdamW(net.parameters(), lr=.002)

        def step(net, opt):
            opt.zero_grad()
            src, tgt = b.randn(2, 7, 8), b.randn(2, 5, 8)
            pred = net(src, tgt, tgt_is_causal=True)
            loss = (pred-tgt).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            return loss.item()

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "prefix"
            model, opt = setup(2)
            step(model, opt)
            head = b.save_checkpoint(path, model, opt)
            expected = step(model, opt)
            final = b.save_checkpoint(Path(tmp) / "continuous", model, opt)
            copy, other = setup(2)
            b.load_checkpoint(path, copy, other, expect=head)
            self.assertEqual(step(copy, other), expected)
            self.assertEqual(b.save_checkpoint(Path(tmp) / "resumed", copy, other), final)
            # Same parameter shapes, different partition into attention heads.
            with self.assertRaisesRegex(ValueError, "architecture|structure"):
                b.load_checkpoint(path, *setup(4), expect=head)


if __name__ == "__main__":
    main()
