# SPDX-License-Identifier: Apache-2.0
"""Explicit, scoped reuse of one pinned Rattle graph process."""

from contextlib import contextmanager
from contextvars import ContextVar
import os
import socket
import struct
import subprocess
import threading
import time

from boros_run.records import require
from . import runtime
from ._transport import _wait

_ACTIVE = ContextVar("boros_session", default=None)
_TIMEOUT = 300
_SIZE = struct.Struct("<Q")


def _remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError
    return seconds


def _read(stream, count, deadline):
    if not count:
        return b""
    stream.settimeout(_remaining(deadline))
    data = stream.recv(count)
    if len(data) == count:
        return data
    if not data:
        raise EOFError
    buf = bytearray(count)
    buf[:len(data)] = data
    view = memoryview(buf)[len(data):]
    while view:
        stream.settimeout(_remaining(deadline))
        n = stream.recv_into(view)
        if not n:
            raise EOFError
        view = view[n:]
    return bytes(buf)


class _Worker:
    """One synchronous caller at a time. No model state lives in the worker."""

    def __init__(self, threads):
        self.threads = threads
        self.pid = os.getpid()
        self.thread = threading.current_thread()
        self.child = self.stream = None
        self.busy = self.closed = False

    def local(self):
        return (not self.closed and os.getpid() == self.pid
                and threading.current_thread() is self.thread)

    def _start(self):
        path = runtime.executable("graph_session")
        parent, child = socket.socketpair()
        try:
            with child:
                self.child = subprocess.Popen([path], stdin=child, stdout=child,
                                              stderr=subprocess.PIPE, bufsize=0)
            self.stream = parent
            os.set_blocking(self.child.stderr.fileno(), False)
        except BaseException:
            parent.close()
            raise

    def _discard(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        if self.child is not None:
            proc, self.child = self.child, None
            proc.stderr.close()
            if self.pid == os.getpid():
                if proc.poll() is None:
                    proc.kill()
                proc.wait()

    def _exited(self, deadline):
        code = _wait(self.child, _remaining(deadline))
        require(not self.child.stderr.read(1), "graph session wrote diagnostics")
        if code == 1:
            raise ValueError("graph_session rejected the request or numerical result")
        require(code == 0, f"graph_session failed, status {code}")

    def request(self, packet, expected):
        require(not self.busy, "cannot re-enter a graph evaluation")
        self.busy = True
        try:
            if self.child is None:
                self._start()
            deadline = time.monotonic() + _TIMEOUT
            stream = self.stream
            try:
                stream.settimeout(_TIMEOUT)
                # PAR2 selects a kernel, leaving the assignment and replay
                # bytes intact. Use the serial frame at the payload limit.
                prefix = b"PAR2" if self.threads == 2 and len(packet) <= (512 << 20) - 4 else b""
                header = _SIZE.pack(len(prefix) + len(packet)) + prefix
                sent = stream.sendmsg([header, packet])
                if sent < len(header):
                    stream.settimeout(_remaining(deadline))
                    stream.sendall(header[sent:])
                if sent < len(header) + len(packet):
                    stream.settimeout(_remaining(deadline))
                    stream.sendall(memoryview(packet)[max(0, sent-len(header)):])
                size, = _SIZE.unpack(_read(stream, _SIZE.size, deadline))
                require(size == expected, "unexpected graph response length")
                data = _read(stream, expected, deadline)
            except EOFError:
                self._exited(deadline)
                raise ValueError("incomplete graph response") from None
            require(not self.child.stderr.read(1), "graph session wrote diagnostics")
            return data
        except BaseException as exc:
            # A failed request cannot leave unread data for the next call.
            # Do not resubmit it. A later request starts a fresh worker.
            self._discard()
            if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
                raise ValueError(f"graph_session exceeded {_TIMEOUT} seconds") from exc
            if isinstance(exc, OSError):
                raise ValueError("graph session communication failed") from exc
            raise
        finally:
            self.busy = False

    def close(self, success):
        self.closed = True
        try:
            if success and self.stream is not None and self.pid == os.getpid():
                deadline = time.monotonic() + _TIMEOUT
                self.stream.settimeout(_TIMEOUT)
                self.stream.sendall(_SIZE.pack(0))
                self.stream.shutdown(socket.SHUT_WR)
                self._exited(deadline)
                require(not self.stream.recv(1), "trailing graph session bytes")
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError("graph session failed to close") from exc
        finally:
            self._discard()


def active():
    worker = _ACTIVE.get()
    return worker if worker is not None and worker.local() else None


def get_num_threads():
    """CPU thread budget for eligible products in the active graph session."""
    worker = active()
    return worker.threads if worker is not None else 1


@contextmanager
def session(*, threads=None):
    """Reuse a checked worker for tensor calls, updates, training and replay.

    The first evaluation starts the worker. Nested scopes share it. Each
    message is checked separately and no operation is retried on failure.
    Training and replay send a complete assignment for every exchange.
    Set threads=2 to split larger matrix products by output row. Nested
    sessions inherit the enclosing thread budget. The default is one.
    """
    if threads is not None:
        require(type(threads) is int and threads in (1, 2), "session threads must be 1 or 2")
    outer = active()
    if outer is not None:
        require(threads is None or threads == outer.threads, "cannot change threads in a nested session")
        yield
        return
    worker = _Worker(1 if threads is None else threads)
    token = _ACTIVE.set(worker)
    success = False
    try:
        yield
        success = True
    finally:
        _ACTIVE.reset(token)
        worker.close(success)
