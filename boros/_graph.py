# SPDX-License-Identifier: Apache-2.0
"""Lower immutable node snapshots to a single checked GRF1 evaluation."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import IntEnum
import math
import struct

from boros_run.records import require
from . import _session, runtime
from ._layout import MAX_CELLS, matrix, offsets

MAX_NODES = 4096
_RECORDING = ContextVar("boros_grad_enabled", default=True)


class Op(IntEnum):
    INPUT = 0
    ADD = 1
    SUB = 2
    MUL = 3
    MATMUL = 4
    DIV = 5
    RELU = 6
    TRANSPOSE = 7
    RESHAPE = 8
    SUM = 9
    BROADCAST_ROWS = 10
    SUM_ROWS = 11
    SOFTMAX = 12
    LOG_SOFTMAX = 13
    EXP = 14
    LOG = 15
    SQRT = 16
    TANH = 17
    SIGMOID = 18
    NEG = 19
    GATHER = 20
    SCATTER = 21
    JOIN = 22
    MAX = 23
    ARGMAX = 24
    BATCH_MATMUL = 25
    MASKED_SOFTMAX = 26
    STOP_GRADIENT = 27
    WINDOW = 28
    SPREAD = 29


def is_grad_enabled():
    return _RECORDING.get()


@contextmanager
def set_grad_enabled(enabled):
    require(type(enabled) is bool, "gradient mode must be boolean")
    token = _RECORDING.set(enabled)
    try:
        yield
    finally:
        _RECORDING.reset(token)


def no_grad():
    """Stop recording edges in this context, independently for each task."""
    return set_grad_enabled(False)


def enable_grad():
    return set_grad_enabled(True)


@dataclass(slots=True, eq=False, repr=False)
class Node:
    """Expressions keep old values alive when a parameter is replaced."""

    op: Op
    shape: tuple[int, ...]
    parents: tuple
    tracked: bool
    data: bytes | None = None
    gradient: object = None
    retain: bool = False
    released: bool = False
    replaced: bool = False
    offsets: bytes = b""

    def read(self):
        if self.data is None:
            evaluate([self])
        return self.data


def ordered(outputs, reverse):
    # Avoid Python's call stack even for a chain of 4,096 nodes. Repeated
    # edges keep the same index, including both inputs of a square.
    stack = [(root, False) for root in reversed(outputs)]
    visited = set()
    order = []
    total = 0
    while stack:
        node, after = stack.pop()
        if node in visited:
            continue
        if reverse and node.replaced:
            raise RuntimeError("a value needed for backward changed after the forward pass")
        if reverse and node.released:
            raise RuntimeError("graph already freed; use retain_graph=True on the first backward")
        if not after and node.parents and (reverse or node.data is None):
            stack.append((node, True))
            stack.extend((parent, False) for parent in reversed(node.parents))
            continue
        total += math.prod(node.shape)
        require(total <= MAX_CELLS, "graph exceeds 16,777,216 elements")
        require(len(order) < MAX_NODES, "graph exceeds 4,096 nodes")
        order.append(node)
        visited.add(node)
    return order


def invoke(packet, expected):
    require(len(packet) <= 512 << 20, "request exceeds 512 MiB")
    worker = _session.active()
    if worker is not None:
        return worker.request(packet, expected)
    result = runtime.invoke(runtime.executable("graph"), packet)
    require(len(result) == expected, "unexpected graph response length")
    return result


def frame(request, ids, node, flags, *, cached=False, expected=None):
    """Emit one node with references only to already serialized parents."""
    op = Op.INPUT if cached else node.op
    a = b = 0
    if op != Op.INPUT:
        a = ids[node.parents[0]]
        b = ids[node.parents[-1]]
    ids[node] = len(ids)
    payload = node.data if op == Op.INPUT else node.offsets
    if expected is not None and op in (Op.WINDOW, Op.SPREAD) and len(request) < len(expected):
        # Older assignments used explicit u32 offsets. Only select the
        # encoding from the reference. Derive every index from this graph.
        explicit = Op.GATHER if op == Op.WINDOW else Op.SCATTER
        if expected[len(request)] == explicit:
            dims = node.shape if op == Op.WINDOW else node.parents[0].shape
            base, stride = struct.unpack("<II", payload)
            op = explicit
            payload = offsets(matrix(dims), (stride, 1), base)
    require(len(request) + 10 + len(payload) <= 512 << 20, "request exceeds 512 MiB")
    request.extend(struct.pack("<BB4H", op, flags, a, b, *matrix(node.shape)))
    request.extend(payload)


def evaluate(outputs, *, seed=None, requested=None, retain_graph=False):
    """Return raw cotangents. Publish nothing until the full run succeeds."""
    reverse = seed is not None
    require(outputs and (not reverse or len(outputs) == 1), "expected one reverse target")
    nodes = ordered(outputs, reverse)
    wanted = set(outputs)
    ids = {}
    request = bytearray(struct.pack("<4sHBB", b"GRF1", len(nodes), reverse, 0))
    layout = []
    size = 0
    for node in nodes:
        value = node in wanted or (node.retain and reverse)
        if requested is None:
            grad = reverse and node.tracked and (node.op == Op.INPUT or node.retain)
        else:
            grad = node in requested
        flags = int(value) + 2*int(grad)
        frame(request, ids, node, flags, cached=not reverse and node.data is not None)
        if flags:
            n = 8 * math.prod(node.shape)
            size += (int(value) + int(grad))*n
            layout.append((node, value, grad, n))
    if reverse:
        request.extend(seed)
    raw = invoke(request, size)
    grads = {}
    pos = 0
    for node, value, grad, n in layout:
        if value:
            node.data = raw[pos:pos+n]
            pos += n
        if grad:
            grads[node] = raw[pos:pos+n]
            pos += n
    if reverse and not retain_graph:
        for node in nodes:
            if node.parents and node.tracked:
                node.released = True
    return grads
