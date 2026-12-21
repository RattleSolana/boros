#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact dense input bytes, snapshots and bounded transport on both paths."""

from hashlib import sha256
import os
from pathlib import Path
import struct
import subprocess
import sys
from unittest import TestCase, main, skipUnless
from unittest.mock import patch

if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from boros import Dataset, Sequential, _transport, optim, runtime, wide
from boros.data import Phase, classes


def model(width=3):
    return Sequential(width, 3, classifier=True, loss="cross_entropy",
                      optimizer=optim.SGD(.03), scale=255)


class Inputs(TestCase):
    def test_ordered_binding(self):
        count, width = 2053, 257
        size = count * width
        backing = b"sentinel" + (bytes(range(256)) * (size//256+1))[:size] + b"tail"
        images = memoryview(backing)[8:8+size].cast("B", (count, width))
        labels = bytes([2, 1, 0]) * (count//3) + bytes([1])
        net = model(width)
        plain = Dataset(images, memoryview(labels), net)
        saved = net.prepare(images, labels)
        images.release()
        self.assertIsNone(plain.table)
        self.assertIs(plain.x[0].obj, backing)
        plain.x[0].release()
        self.assertEqual(len(plain.x), count)
        self.assertEqual(plain.x[-1], backing[-width-4:-4])
        self.assertEqual(plain.x[2::-1], tuple(plain.x[i] for i in (2, 1, 0)))
        for index in (-count-1, count):
            with self.assertRaises(IndexError):
                plain.x[index]
        table = bytearray()
        for i, label in enumerate(labels):
            start = 8 + width*i
            table.extend(backing[start:start+width])
            table.extend(struct.pack("<3d", *(float(j == label) for j in range(3))))
        header = b"Boros/DenseData/v2\0" + struct.pack("<IHHB", count, width, 3, 1)
        self.assertEqual(plain.digest, sha256(header + table).hexdigest())
        self.assertEqual(saved.digest, plain.digest)
        self.assertEqual(saved.table, table)
        args = ([Phase(1, .03, 127, None)], 0, 0, False, False)
        [raw] = wide._chunks(net, plain, *args)
        [prepared] = wide._chunks(net, saved, *args)
        self.assertEqual(raw, prepared)
        self.assertEqual(raw[0], table)
        self.assertEqual(raw[2:], (17, count))

    def test_mutable_backing(self):
        net = model()
        data = bytearray(range(12))
        labels = bytearray([1, 2, 1, 0])
        x = memoryview(data).cast("B", (4, 3)).toreadonly()
        y = memoryview(labels).toreadonly()
        saved = net.prepare(x, y)
        baseline = net.fit(x, y)
        data[:] = bytes(12)
        labels[:] = bytes(4)
        self.assertEqual(bytes(saved.x[0]), bytes(range(3)))
        self.assertEqual(saved.y, classes([1, 2, 1, 0], 3))
        self.assertEqual(net.fit(saved), baseline)
        self.assertTrue(baseline.verify(saved, expanded=True))
        with self.assertRaisesRegex(ValueError, "ordered training data"):
            baseline.verify(x, y)

    def test_labels(self):
        labels = memoryview(bytes(range(8)))[::-2]
        self.assertEqual(classes(labels, 8), classes([7, 5, 3, 1], 8))
        for bad in (bytes([0, 3]), bytearray([255]), memoryview(bytes(2)).cast("?")):
            with self.assertRaisesRegex(ValueError, "class label"):
                classes(bad, 3)
        with patch("boros.data.MAX_ROWS", 2), self.assertRaisesRegex(ValueError, "too many"):
            classes(bytes(3), 3)


class Transport(TestCase):
    def test_reference_packets(self):
        net = model()
        x = memoryview(bytes(range(15))).cast("B", (5, 3))
        labels = bytes([2, 0, 1, 1, 0])
        saved = net.prepare(x, labels)
        captured = []
        invoke = runtime.invoke

        def record(path, request):
            if path.name.startswith("dense_"):
                captured.append((path.name, bytes(request.materialize())))
            return invoke(path, request)

        def run(*inputs):
            captured.clear()
            trained = net.fit(*inputs, batch_size=3, epochs=2)
            self.assertTrue(trained.verify(*inputs))
            self.assertTrue(trained.verify(*inputs, expanded=True))
            self.assertTrue(trained.diagnose(*inputs)["match"])
            return trained, trained.evaluate(*inputs), trained.predict(x), tuple(captured)

        with patch.object(runtime, "invoke", side_effect=record):
            actual = run(x, labels)
            self.assertEqual(run(saved), actual)
            with patch.object(_transport, "_DENSE_INLINE", 0):
                self.assertEqual(run(x, labels), actual)
                self.assertEqual(run(saved), actual)
        self.assertEqual({name for name, _ in actual[-1]},
                         {"dense_net", "dense_predict", "dense_verify", "dense_diff"})

    @skipUnless(hasattr(os, "memfd_create"), "anonymous files unavailable")
    def test_partial_input_falls_back_before_launch(self):
        class Sections:
            attempts = 0

            def __len__(self):
                return 7

            def __iter__(self):
                self.attempts += 1
                yield b"123"
                if self.attempts == 1:
                    raise OSError("interrupted input")
                yield b"4567"

        parts = Sections()
        packet = _transport.Packet(b"abc", parts, b"xyz")
        cmd = [sys.executable, "-IB", "-c", "import sys; print(sys.stdin.read(), end='')"]
        with patch.object(subprocess, "Popen", wraps=subprocess.Popen) as launch:
            result = _transport.exchange(cmd, packet, 10)
        self.assertEqual(launch.call_count, 1)
        self.assertEqual(parts.attempts, 2)
        self.assertEqual((result.returncode, result.stderr, result.stdout), (0, b"", b"abc1234567xyz"))

    def test_resolved_executable_name(self):
        # A checked path may be a symbolic link to a digest-named binary.
        packet = _transport.Packet(b"one", b"two")
        with patch("boros.runtime.exchange", return_value=subprocess.CompletedProcess([], 0, b"ok", b"")) as f:
            path = Path("resolved")
            self.assertEqual(runtime.invoke(path, packet), b"ok")
            f.assert_called_once_with([path], packet, timeout=300)

    def test_inconsistent_sections_rejected_before_launch(self):
        packet = _transport.Packet(b"prefix", [b"too long"])
        for limit in (0, 1024):
            with (patch.object(_transport, "_DENSE_INLINE", limit),
                  patch.object(subprocess, "Popen", side_effect=AssertionError("unexpected child")),
                  self.assertRaisesRegex(ValueError, "section length")):
                _transport.exchange([sys.executable], packet, 10)


if __name__ == "__main__":
    main()
