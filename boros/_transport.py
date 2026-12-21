# SPDX-License-Identifier: Apache-2.0
"""Bounded waits for short-lived checked programs on Linux."""

from contextlib import ExitStack
import math
import os
import select
import subprocess
import time

# Keep very large requests on the streaming path to limit in-memory copies.
_INLINE = 16 << 20
_DENSE_INLINE = 96 << 20


class Packet:
    """Repeatable wire sections whose lengths are measured in bytes.

    Dense tables can emit bounded blocks. A failed anonymous file setup may
    replay the sections through a pipe before the child starts.
    """

    def __init__(self, *parts):
        self.parts = parts

    def __len__(self):
        return sum(map(len, self.parts))

    def __iter__(self):
        for part in self.parts:
            if isinstance(part, (bytes, bytearray, memoryview)):
                yield part
            else:
                yield from part

    def materialize(self):
        if len(self.parts) == 1 and isinstance(self.parts[0], (bytes, bytearray, memoryview)):
            return self.parts[0]
        data = bytearray()
        for part in self:
            data.extend(part)
        if len(data) != len(self):
            raise ValueError("incorrect packet section length")
        return data


def _wait(child, timeout):
    """Wait for exit readiness without polling the process at sleep intervals."""
    if not hasattr(os, "pidfd_open"):
        return child.wait(timeout=timeout)
    try:
        fd = os.pidfd_open(child.pid)
    except OSError:
        # Some kernels and sandbox profiles permit launching a child but
        # do not provide a process descriptor for it.
        return child.wait(timeout=timeout)
    try:
        events = select.poll()
        events.register(fd, select.POLLIN)
        deadline = time.monotonic() + timeout
        if not events.poll(math.ceil(timeout*1000)) and child.poll() is None:
            raise subprocess.TimeoutExpired(child.args, timeout)
        return child.wait(timeout=max(0, deadline-time.monotonic()))
    finally:
        os.close(fd)


def _file(stack, name):
    return stack.enter_context(os.fdopen(os.memfd_create(name), "w+b"))


def exchange(command, request, timeout):
    """Return a single response. Fall back only before the program starts."""
    segmented = isinstance(request, Packet)

    def stream():
        data = request.materialize() if segmented else request
        return subprocess.run(command, input=data, capture_output=True, timeout=timeout)

    if len(request) > (_DENSE_INLINE if segmented else _INLINE) or not hasattr(os, "memfd_create"):
        return stream()
    with ExitStack() as stack:
        try:
            source = _file(stack, "boros-input")
            output = _file(stack, "boros-output")
            errors = _file(stack, "boros-stderr")
            if segmented:
                written = sum(source.write(part) for part in request)
                if written != len(request):
                    raise ValueError("incorrect packet section length")
            else:
                source.write(request)
            source.seek(0)
        except OSError:
            stack.close()
            return stream()

        with subprocess.Popen(command, stdin=source, stdout=output, stderr=errors) as child:
            try:
                code = _wait(child, timeout)
            except BaseException:
                child.kill()
                child.wait()
                raise
        # The caller discards output on failure and only needs to know
        # whether the child wrote anything to stderr.
        errors.seek(0)
        error = errors.read(1)
        output.seek(0)
        raw = output.read() if code == 0 and not error else b""
        return subprocess.CompletedProcess(command, code, raw, error)
