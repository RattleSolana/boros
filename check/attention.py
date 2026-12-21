#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Visibility, tiling and attention gradients without framework dependencies."""

from pathlib import Path
import sys
from unittest import TestCase, main

if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boros as b
from boros.nn import functional as F


class Attention(TestCase):
    def test_flags(self):
        mask = b.ones(2, 3, dtype=b.bool).tril()
        self.assertEqual(mask.tolist(), [[True, False, False], [True, True, False]])
        self.assertEqual((~mask).tolist(), b.ones(2, 3, dtype=b.bool).triu(1).tolist())
        self.assertEqual((mask | ~mask).tolist(), [[True]*3]*2)
        self.assertEqual((mask & ~mask)[0].tolist(), [False]*3)
        self.assertTrue(mask[0, 0])
        self.assertFalse(mask[1, 2])
        self.assertEqual(mask.reshape(-1).shape, (6,))
        with self.assertRaises(ValueError):
            b.tensor([True, False], requires_grad=True)
        with self.assertRaises(ValueError):
            b.tensor([[True], [False, True]])

    def test_selection(self):
        x = b.tensor([[1, -1], [3, -4]], requires_grad=True)
        self.assertEqual(x.eq(3).tolist(), [[False, False], [True, False]])
        self.assertEqual(x[x > 0].tolist(), [1, 3])
        self.assertEqual(x.tril().tolist(), [[1, 0], [3, -4]])
        self.assertEqual(x.triu().tolist(), [[1, -1], [0, -4]])
        y = x.masked_fill(x < 0, 2)
        self.assertEqual(y.tolist(), [[1, 2], [3, 2]])
        y.sum().backward()
        self.assertEqual(x.grad.tolist(), [[1, 0], [1, 0]])

    def test_masked_gradient(self):
        q = b.tensor([[1.], [1.]], requires_grad=True)
        k = b.tensor([[1.e100], [-1000.], [-1000.]], requires_grad=True)
        v = b.tensor([[9.], [1.], [3.]], requires_grad=True)
        mask = b.tensor([[False, True, True], [False]*3])
        z = F.scaled_dot_product_attention(q, k, v, mask)
        self.assertEqual(z.tolist(), [[2], [0]])
        z.sum().backward()
        self.assertEqual(q.grad.tolist(), [[0], [0]])
        self.assertEqual(k.grad.tolist(), [[0], [-.5], [.5]])
        self.assertEqual(v.grad.tolist(), [[0], [.5], [.5]])

    def test_causal(self):
        k = b.zeros(3, 2)
        v = b.tensor([[1], [3], [8]])
        expected = [[1], [2], [4]]
        self.assertEqual(F.scaled_dot_product_attention(k, k, v, is_causal=True).tolist(), expected)
        bias = b.tensor([[0, 0, 0], [0, -1000, -1000], [0, 0, -1000]])
        self.assertEqual(F.scaled_dot_product_attention(k, k, v, bias).tolist(), [[4], [1], [2]])
        self.assertEqual(F.scaled_dot_product_attention(k, k, v, dropout_p=1).tolist(), [[0]]*3)

    def test_tiled(self):
        x = b.ones(128, 8, 8, 16, requires_grad=True)
        y = b.ones(128, 8, 16, 8, requires_grad=True)
        z = x @ y
        self.assertEqual(z.shape, (128, 8, 8, 8))
        z.sum().backward()
        self.assertEqual(z.sum().item(), 16*z.numel())
        self.assertEqual(x.grad.sum().item(), 8*x.numel())
        self.assertEqual(y.grad.sum().item(), 8*y.numel())

    def test_shapes(self):
        x = b.ones(2, 3, 5, 4)
        with self.assertRaises(ValueError):
            F.scaled_dot_product_attention(x, x, x, is_causal=True, attn_mask=b.ones(5, 5))
        with self.assertRaises(ValueError):
            F.scaled_dot_product_attention(x, x, x, attn_mask=b.ones(3, 3))
        with self.assertRaises(ValueError):
            F.scaled_dot_product_attention(x, x[:, :2], x[:, :2], enable_gqa=True)
        with self.assertRaises(ValueError):
            F.scaled_dot_product_attention(x, x, x[:, :, :2])


if __name__ == "__main__":
    main()
