#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Process exchange, bounded timeouts and fallback equivalence."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import struct
import subprocess
import sys
from unittest import TestCase, main, skipUnless
from unittest.mock import patch

if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from boros import _transport, runtime


def python(source):
    return [sys.executable, "-I", "-B", "-c", source]


def echo(request):
    cmd = python("import sys;sys.stdout.buffer.write(sys.stdin.buffer.read()[::-1])")
    result = _transport.exchange(cmd, request, 10)
    assert result.returncode == 0 and not result.stderr
    return result.stdout


def fds():
    return len(list(Path("/proc/self/fd").iterdir()))


class Transport(TestCase):
    def test_binary_and_eof(self):
        for size in (0, 1, 4095, 4096, 4097, 65537, 1000003):
            request = bytearray(os.urandom(size))
            self.assertEqual(echo(request), request[::-1])

    def test_failure(self):
        command = python("import sys; print('discard'); sys.exit(1)")
        self.assertEqual(_transport.exchange(command, b"", 10).returncode, 1)
        command = python("import sys; sys.stderr.write('x'*1000000)")
        self.assertTrue(_transport.exchange(command, b"", 10).stderr)
        invalid = b"GRF1"
        with self.assertRaisesRegex(ValueError, "rejected"):
            runtime.invoke(runtime.executable("graph"), invalid)

    def test_timeout(self):
        before = fds()
        for fallback in (False, True):
            with (
                patch.object(_transport, "_INLINE", -1 if fallback else 1024),
                self.assertRaises(subprocess.TimeoutExpired),
            ):
                _transport.exchange(python("import time; time.sleep(30)"), b"", .05)
        self.assertEqual(before, fds())

    def test_concurrent(self):
        before = fds()
        requests = [os.urandom(i*101) for i in range(16)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            self.assertEqual(list(pool.map(echo, requests)), [r[::-1] for r in requests])
        self.assertEqual(before, fds())

    def test_pipes(self):
        path = runtime.executable("graph")
        raw = (struct.pack("<4sHBB", b"GRF1", 2, 1, 0) +
               struct.pack("<BB4Hd", 0, 3, 0, 0, 1, 1, 3) +
               struct.pack("<BB4Hd", 3, 1, 0, 0, 1, 1, -2))
        actual = runtime.invoke(path, raw)
        self.assertEqual(actual, struct.pack("<3d", 3, -12, 9))
        with patch.object(_transport, "_INLINE", 0):
            self.assertEqual(runtime.invoke(path, raw), actual)
        with patch.object(os, "pidfd_open", side_effect=OSError, create=True):
            self.assertEqual(runtime.invoke(path, raw), actual)

    @skipUnless(hasattr(os, "memfd_create"), "anonymous files unavailable")
    def test_partial_setup(self):
        before = fds()
        create = os.memfd_create

        def limited(name):
            if name.endswith("output"):
                raise PermissionError("no more anonymous files")
            return create(name)

        with patch.object(os, "memfd_create", side_effect=limited):
            self.assertEqual(echo(b"check"), b"kcehc")
        self.assertEqual(before, fds())


if __name__ == "__main__":
    main()
