#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the optional NumPy bridge against the scalar tensor and mask constructors."""

import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main

import numpy as np

if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boros as b
from boros.data import LIMIT
from boros.utils.data import ArrayDataset, DataLoader, Subset, TensorDataset, default_collate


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

    def test_scalars_in_masks(self):
        # NumPy flags inside a list are boolean. NumPy numbers are not.
        self.assertEqual(b.tensor([True, np.False_]).tolist(), [True, False])
        for value in (np.float64(2.5), np.int64(1)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                b.tensor([True, value])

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


class ArrayBatches(TestCase):
    def test_only_materialize_selected_rows(self):
        rows = np.arange(60_000, dtype=">i4")
        pixels = np.arange(60_000 * 6, dtype=np.float32).reshape(-1, 3, 2)[:, ::-1]
        mask = rows % 2 == 0
        dataset = ArrayDataset(pixels, rows, mask)
        self.assertEqual(len(dataset), 60_000)
        self.assertEqual(dataset[-1][1].item(), 59_999.)
        self.assertEqual(dataset[:3][2].tolist(), [True, False, True])
        self.assertEqual(dataset[0][2].shape, ())
        indices = [59999, 1, 1, 7]
        selected = Subset(dataset, indices)
        [(x, y, flags)] = DataLoader(selected, batch_size=4)
        self.assertEqual(x.tolist(), pixels[indices].tolist())
        self.assertEqual(y.tolist(), indices)
        self.assertEqual(flags.tolist(), mask[indices].tolist())
        self.assertEqual(flags.dtype, b.bool)
        pixels[0] = np.inf
        pixels[59999] = 0
        self.assertNotEqual(x[0].tolist(), dataset[59999][0].tolist())
        self.assertEqual(next(iter(DataLoader(selected, batch_size=2)))[0][0].tolist(),
                         np.zeros((3, 2)).tolist())
        with self.assertRaises(ValueError):
            next(iter(DataLoader(dataset, batch_size=1)))

    def test_memmap_header_and_deterministic_resume(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.bin"
            values = np.arange(5_040, dtype=np.float32)
            values.tofile(path)
            disk = np.memmap(path, dtype=np.float32, mode="r", shape=(5_040, 1))
            dataset = ArrayDataset(disk, memoryview(values))
            disk.resize((720, 7))
            values.resize((2520, 2))
            self.assertEqual(dataset[0][0].shape, (1,))
            self.assertEqual(dataset[0][1].shape, ())
            loader = DataLoader(dataset, batch_size=256, shuffle=True, seed=314)
            batches = [(x.numpy().tobytes(), y.numpy().tobytes()) for x, y in loader.iter_epoch(3)]
            self.assertEqual([len(t[1]) for t in batches], [256*8]*19 + [176*8])
            self.assertTrue(all(a == b_ for a, b_ in batches))
            self.assertEqual(batches[8:], [(x.numpy().tobytes(), y.numpy().tobytes())
                                          for x, y in loader.iter_epoch(3, start_batch=8)])
            del dataset, loader, disk

    def test_collate_nested_arrays_and_masks(self):
        samples = [{"data": np.arange(2)+i, "label": np.uint8(i),
                    "valid": np.array([False, bool(i)]), "flag": i == 0} for i in range(3)]
        batch = default_collate(samples)
        self.assertEqual(batch["data"].tolist(), [[0., 1.], [1., 2.], [2., 3.]])
        self.assertEqual(batch["label"].tolist(), [0., 1., 2.])
        self.assertEqual(batch["valid"].tolist(), [[False, False], [False, True], [False, True]])
        self.assertEqual(batch["flag"].tolist(), [True, False, False])
        dataset = TensorDataset(batch["data"], batch["valid"])
        for a, c in zip(next(iter(DataLoader(dataset, 3))), default_collate(list(dataset)), strict=True):
            self.assertEqual(a.tolist(), c.tolist())
        for values in ([batch["flag"], batch["valid"]], [np.ones(1), np.ones(2)],
                       [np.ones(1), np.array([True])], [True, 0], [np.array([1j])]):
            with self.assertRaises(ValueError):
                default_collate(values)

    def test_bounded_before_copy(self):
        valid = np.ones((8, 2))
        for args in ((), (None,), (np.array(1.),), (valid, valid[:4]), (np.ma.array(valid),),
                     (valid.astype(object),), (valid + 1j,), (np.zeros((3, 0)),),
                     (np.broadcast_to(0., (1, 4097)),), (np.zeros((1,)*9),)):
            with self.assertRaises(ValueError):
                ArrayDataset(*args)
        large = np.broadcast_to(0., (4097, 4096, 4096))
        dataset = ArrayDataset(large)
        with self.assertRaises(ValueError):
            next(iter(DataLoader(dataset, batch_size=4096, shuffle=True)))
        with self.assertRaises(ValueError):
            dataset[:]
        with self.assertRaises(ValueError):
            default_collate([large[0], large[1]])
        with self.assertRaises(TypeError):
            dataset[True]
        self.assertEqual(len(DataLoader(ArrayDataset(valid[:0]), 2)), 0)


if __name__ == "__main__":
    main()
