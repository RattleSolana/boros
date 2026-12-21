#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the optional NumPy bridge against the scalar tensor and mask constructors."""

import math
from pathlib import Path
import sys
from unittest import TestCase, main

import numpy as np

if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boros as b
from boros.data import LIMIT


class Arrays(TestCase):
    def assert_exact(self, a):
        old = b.tensor(a.tolist())
        new = b.from_numpy(a)
        self.assertEqual((new.shape, new.dtype), (a.shape, old.dtype))
        self.assertEqual(new.numpy().tobytes(), old.numpy().tobytes())
        self.assertEqual(new.numpy().dtype, old.numpy().dtype)
        self.assertEqual(new.numpy().shape, a.shape)
        self.assertTrue(new.numpy().flags.c_contiguous)

    def test_numeric_layouts(self):
        # Include exact integer conversion boundaries and non-native byte orders.
        for dtype in ("<i2", ">i2", ">i8", "u1", "<f2", ">f4", "<f8", ">f8", np.longdouble):
            a = np.arange(60).astype(dtype).reshape(3, 4, 5)
            for v in (a, a.T, a[0, 0, 0:1].reshape(()), np.asfortranarray(a),
                      a[::-1, 2:, ::-2], np.broadcast_to(a[0], (7, 4, 5))):
                with self.subTest(dtype=dtype, strides=v.strides):
                    self.assert_exact(v)
        self.assert_exact(np.array([-2**63, -(2**53+1), 2**53+3, 2**63-1], dtype=">i8"))
        self.assert_exact(np.array([2**63+1025, 2**64-1], dtype="u8"))
        self.assert_exact(np.array([0., -0., 5e-324, -5e-324, -LIMIT, LIMIT]))

    def test_owned_storage(self):
        a = np.arange(6.).reshape(2, 3)
        t = b.tensor(a, requires_grad=True)
        a[:] = np.nan
        t.numpy()[:] = -1.
        np.asarray(t)[:] = -2.
        self.assertEqual(t.tolist(), [[0., 1., 2.], [3., 4., 5.]])
        view = t.__array__(copy=False)
        self.assertFalse(view.flags.writeable)
        with self.assertRaises(ValueError):
            view.setflags(write=True)
        with self.assertRaises(ValueError):
            t.__array__(dtype=np.float32, copy=False)
        (t*t).sum().backward()
        self.assertEqual(t.grad.tolist(), [[0., 2., 4.], [6., 8., 10.]])

    def test_masks(self):
        a = np.array([[0, 1, 2], [0, 128, 255]], dtype=np.uint8).view(np.bool_)
        for v in (a, a.T, a[:, ::-1], np.array(False)):
            self.assert_exact(v)
        mask = b.from_numpy(a)
        a[:] = False
        mask.numpy()[:] = False
        self.assertEqual(mask.tolist(), [[False, True, True], [False, True, True]])
        self.assertEqual(np.asarray(mask, dtype=np.uint8).tolist(), [[0, 1, 1], [0, 1, 1]])
        self.assertEqual(mask._bits, bytes([0, 1, 1, 0, 1, 1]))
        self.assertFalse(mask.__array__(copy=False).flags.writeable)
        with self.assertRaises(ValueError):
            b.tensor(a, requires_grad=True)
        with self.assertRaises(ValueError):
            b.tensor(a, dtype=b.float64)

    def test_reject_invalid(self):
        high = math.nextafter(LIMIT, math.inf)
        for bad in (np.nan, -np.inf, np.inf, high, -high):
            with self.assertRaises(ValueError):
                b.tensor(np.array([0., bad, 0.], dtype=">f8"))
            with self.assertRaises(ValueError):
                b.tensor(np.array([bad]), dtype=b.bool)
        if np.finfo(np.longdouble).maxexp > 1024:
            with self.assertRaises(ValueError):
                b.tensor(np.array([np.finfo(np.longdouble).max]))
        for data in (np.array([1+1j]), np.array(["0"]), np.array([None]),
                     np.ma.array([1., 2.], mask=[False, True])):
            with self.assertRaises(ValueError):
                b.from_numpy(data)
        for shape in ((0,), (4097,), (1,)*9, (4096, 4096, 2)):
            for value in (False, 1.):
                with self.assertRaises(ValueError):
                    b.from_numpy(np.broadcast_to(value, shape))

    def test_scalar_fallback(self):
        class Encoded(np.ndarray):
            def tolist(self):
                return [19]

        self.assertEqual(b.tensor(np.array([8.]).view(Encoded)).tolist(), [19.])
        self.assert_exact(np.array([1, 2., 3], dtype=object))
        # Object arrays carry no boolean dtype. Preserve explicit mask selection.
        values = np.array([False, True], dtype=object)
        with self.assertRaises(ValueError):
            b.from_numpy(values)
        self.assertEqual(b.tensor(values, dtype=b.bool).tolist(), [False, True])


if __name__ == "__main__":
    main()
