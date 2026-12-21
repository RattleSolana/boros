# SPDX-License-Identifier: Apache-2.0
"""Lower immutable node snapshots to a single checked GRF1 evaluation."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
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
    LT = 30
    EQ = 31
    GATE = 32
    # 33 is reserved for the gate pullback inside graph_math.
    BROADCAST_COLS = 34
    SUM_COLS = 35
    EXPAND_SCALAR = 36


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

    # A comparison or stopped gradient may still depend on current parameters.
    live: bool = field(init=False)

    def __post_init__(self):
        self.live = self.tracked or any(parent.live for parent in self.parents)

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
        if not after and node.parents and (reverse or node.data is None):
            stack.append((node, True))
            for parent in reversed(node.parents):
                stack.append((parent, False))
            continue
        total += math.prod(node.shape)
        require(total <= MAX_CELLS, "graph exceeds 16,777,216 elements")
        require(len(order) < MAX_NODES, "graph exceeds 4,096 nodes")
        order.append(node)
        visited.add(node)
    return order


def reverse_order(output):
    """Keep forward dependencies but only follow differentiable edges for gradients."""
    nodes = ordered([output], True)
    active = {output}
    for node in reversed(nodes):
        if node not in active:
            continue
        if node.released:
            raise RuntimeError("graph already freed; use retain_graph=True on the first backward")
        for parent in node.parents:
            if parent.tracked:
                active.add(parent)
    return nodes, active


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
    if expected is not None and op in (Op.BROADCAST_COLS, Op.SUM_COLS, Op.EXPAND_SCALAR):
        # A pre-column trace uses row-major u32 offsets. Trust only its
        # choice of encoding and reconstruct the mapping independently.
        explicit = Op.SCATTER if op == Op.SUM_COLS else Op.GATHER
        if len(request) < len(expected) and expected[len(request)] == explicit:
            dims = node.parents[0].shape if op == Op.SUM_COLS else node.shape
            payload = offsets(matrix(dims), (int(op != Op.EXPAND_SCALAR), 0))
            op = explicit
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
    m, n = matrix(node.shape)
    request.extend(struct.pack("<BB4H", op, flags, a, b, m, n))
    if payload:
        request.extend(payload)


def evaluate(outputs, *, seed=None, requested=None, retain_graph=False):
    """Return raw cotangents. Publish nothing until the full run succeeds."""
    reverse = seed is not None
    require(outputs and (not reverse or len(outputs) == 1), "expected one reverse target")
    nodes, active = reverse_order(outputs[0]) if reverse else (ordered(outputs, False), set())
    wanted = set(outputs)
    ids = {}
    request = bytearray(struct.pack("<4sHBB", b"GRF1", len(nodes), reverse, 0))
    layout = []
    size = 0
    for node in nodes:
        value = node in wanted or (node.retain and node in active)
        if requested is None:
            grad = node in active and (node.op == Op.INPUT or node.retain)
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
        for node in active:
            if node.parents:
                node.released = True
    return grads
