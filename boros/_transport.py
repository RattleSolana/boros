# SPDX-License-Identifier: Apache-2.0
"""Bounded waits for short-lived graph evaluations on Linux."""

from contextlib import ExitStack
import math
import os
import select
import subprocess
import time

# Keep very large requests on the streaming path to limit in-memory copies.
_INLINE = 16 << 20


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
    if len(request) > _INLINE or not hasattr(os, "memfd_create"):
        return subprocess.run(command, input=request, capture_output=True, timeout=timeout)
    with ExitStack() as stack:
        try:
            source = _file(stack, "boros-input")
            output = _file(stack, "boros-output")
            errors = _file(stack, "boros-stderr")
            source.write(request)
            source.seek(0)
        except OSError:
            stack.close()
            return subprocess.run(command, input=request, capture_output=True, timeout=timeout)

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
