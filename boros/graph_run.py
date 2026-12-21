# SPDX-License-Identifier: Apache-2.0
"""Training traces for scalar objectives. A trace includes every supplied input."""

from dataclasses import dataclass, field
import struct

from boros_run.records import (
    decode_record, digest, encode, fields, read, require, unhex, unique_write,
)
from . import _session, optim, runtime
from ._graph import MAX_NODES, Op, frame, matrix, reverse_order
from .data import MAX_UPDATES, integer, number
from .network import _signature_tools
from .tensor import Tensor

_LIMIT = 512 << 20
_KIND = "graph-run"
_FIELDS = (("value",), ("value", "momentum_buffer"), ("value", "exp_avg", "exp_avg_sq"))


def _invoke(packet, size):
    require(len(packet) <= _LIMIT, "graph run exceeds 512 MiB")
    worker = _session.active()
    if worker is not None:
        return worker.request(packet, size)
    result = runtime.invoke(runtime.executable("graph_train"), packet)
    require(len(result) == size, "unexpected graph training response length")
    return result


def _layout(request, result):
    """Read the initial dimensions for reporting. Rattle checks the entire packet."""
    require(type(request) is bytes and type(result) is bytes, "expected immutable run bytes")
    require(len(request) + len(result) + 8 <= _LIMIT, "graph replay exceeds 512 MiB")
    require(len(request) >= 18, "truncated graph run")
    magic, count, steps, slots, reserved = struct.unpack_from("<4sHHBB", request)
    require(magic in (b"GTR1", b"GTR2") and 0 < count < MAX_NODES and steps
            and slots <= 2 and not reserved,
            "invalid graph training header")
    pos = 18
    lengths = []
    for _ in range(count):
        require(pos+4 <= len(request), "truncated graph parameter")
        m, n = struct.unpack_from("<HH", request, pos)
        require(0 < m <= 4096 and 0 < n <= 4096, "invalid graph parameter shape")
        lengths.append(8*m*n)
        pos += 4 + 8*m*n*(1+slots)
    require(pos < len(request), "missing graph schedule")
    require(len(result) == steps*8 + sum(lengths)*(1+slots), "wrong graph claim length")
    return steps, _FIELDS[slots], lengths


@dataclass(frozen=True, slots=True)
class Difference:
    """First differing byte. Steps are one-based, all other offsets zero-based."""

    offset: int
    xor: int
    field: str
    element: int
    byte: int
    parameter: int | None = None
    step: int | None = None


@dataclass(frozen=True, slots=True, repr=False)
class GraphRun:
    """Self-contained numerical replay, including batches, masks, weights and slots.

    Keep this file as private as its training data. Loading verifies the exact
    replay. To check a particular assignment also pin the request or reconstruct
    it independently with optimizer.run(losses, verify=run).
    """

    request: bytes
    result: bytes
    _signed: bool = field(default=False, init=False, compare=False)

    def __post_init__(self):
        _layout(self.request, self.result)

    @property
    def request_sha256(self):
        return digest(self.request)

    @property
    def losses(self):
        """Pre-update scalar loss for every step in execution order."""
        steps = struct.unpack_from("<H", self.request, 6)[0]
        return struct.unpack_from(f"<{steps}d", self.result)

    def delta(self, claim=None):
        """XOR of independently recomputed output and the proposed result."""
        claim = self.result if claim is None else claim
        require(type(claim) is bytes and len(claim) == len(self.result), "wrong graph claim length")
        packet = struct.pack("<4sI", b"DGT1", len(claim)) + claim + self.request
        return _invoke(packet, len(claim))

    def difference(self, claim=None):
        """Locate the first difference in a loss, parameter, velocity or moment."""
        mask = self.delta(claim)
        if mask.count(0) == len(mask):
            return None
        offset = next(i for i, x in enumerate(mask) if x)
        steps, names, lengths = _layout(self.request, self.result)
        if offset < 8*steps:
            return Difference(offset, mask[offset], "loss", 0, offset % 8, step=offset//8+1)
        pos = 8*steps
        for i, length in enumerate(lengths):
            for name in names:
                if offset < pos+length:
                    element, byte = divmod(offset-pos, 8)
                    return Difference(offset, mask[offset], name, element, byte, parameter=i)
                pos += length
        raise AssertionError("inconsistent graph layout")

    def verify(self, *, request_sha256=None):
        """Raise on altered arithmetic or a mismatch with a supplied assignment."""
        if request_sha256 is not None:
            unhex(request_sha256, 32)
            require(request_sha256 == self.request_sha256, "graph request differs from expected SHA-256")
        change = self.difference()
        if change is not None:
            raise ValueError(f"graph replay differs at {change}")
        return True

    def _body(self):
        return {"format": "BOROS-GRAPH-RUN-1", "request_bytes": len(self.request),
                "request": self.request_sha256, "result": digest(self.result)}

    def save(self, path, *, sign_with=None):
        """Create a new file. Return its SHA-256 for an independent channel."""
        require(not self._signed or sign_with is not None, "use sign_with to reissue a signed run")
        record = {"body": self._body()}
        if sign_with is not None:
            signing = _signature_tools()
            record = signing.sign(signing.private_key(sign_with), _KIND, record["body"])
        header = encode(record)
        data = struct.pack("<4sI", b"BGR1", len(header)) + header + self.request + self.result
        unique_write(path, data)
        return digest(data)

    @classmethod
    def load(cls, path, *, expect=None, owner=None, request_sha256=None):
        """Check the envelope, any required signature, and replay before returning."""
        raw = read(path, _LIMIT + 4096)
        if expect is not None:
            unhex(expect, 32)
            require(digest(raw) == expect, "file differs from expected SHA-256")
        require(len(raw) >= 8 and raw[:4] == b"BGR1", "invalid graph run file")
        size = struct.unpack_from("<I", raw, 4)[0]
        require(0 < size <= 4096 and 8+size < len(raw), "invalid graph run header")
        pos = 8+size
        record = decode_record(raw[8:pos])
        signed = owner is not None or "signature" in record
        if signed:
            require(owner is not None and expect is not None, "signed runs require an owner and a pinned head")
            signing = _signature_tools()
            body = signing.authenticate(record, _KIND, signing.public_id(owner))
        else:
            fields(record, "body")
            body = record["body"]
        fields(body, "format", "request_bytes", "request", "result")
        end = pos + integer("request length", body["request_bytes"], 18, len(raw)-pos)
        run = cls(raw[pos:end], raw[end:])
        require(body == run._body(), "graph bytes differ from the record")
        object.__setattr__(run, "_signed", signed)
        run.verify(request_sha256=request_sha256)
        return run


class _Request:
    """Defer copying large immutable payloads until the final join.

    The logical length includes the active tail so legacy assignment offsets
    stay correct across any number of separate payloads.
    """

    __slots__ = ("parts", "size", "tail")

    def __init__(self, header):
        self.parts = [header]
        self.size = 0
        self.tail = header

    def __len__(self):
        return self.size + len(self.tail)

    def extend(self, data):
        # Buffer small writes to keep the number of fragments bounded.
        if len(data) < 4096 or type(data) is not bytes:
            self.tail.extend(data)
        else:
            self.size += len(self.tail) + len(data)
            self.tail = bytearray()
            self.parts.extend((data, self.tail))

    def finish(self, steps):
        struct.pack_into("<H", self.parts[0], 6, steps)
        return b"".join(self.parts)


def _initial(active, states, slots, limit, magic):
    size = sum(p.numel()*8*(1+slots) for p in active)
    require(size*2 + 4*len(active) + 26 <= _LIMIT, "graph replay exceeds 512 MiB")
    packet = bytearray(struct.pack("<4sHHBBd", magic, len(active), 0, slots, 0, limit))
    for p, state in zip(active, states, strict=True):
        packet.extend(struct.pack("<HH", *matrix(p.shape)))
        packet.extend(p._node.read())
        if not state.buffers:
            packet.extend(bytes(8*p.numel()*slots))
        for slot in state.buffers:
            packet.extend(slot)
    return _Request(packet), size


def _rules(packet, active, states, rules, copies):
    # SGD rules do not depend on the update number. Adam's bias correction
    # changes at each step, including when the loss graph is identical.
    same = copies > 1 and isinstance(rules[0], optim.SGD)
    start = len(packet)
    for _ in range(1 if same else copies):
        for i, (p, state, config) in enumerate(zip(active, states, rules, strict=True)):
            count = state.count + (copies if same else 1)
            require(count <= MAX_UPDATES, "optimizer step limit reached")
            powers, args = optim._advance(config, state)
            packet.extend(struct.pack("<HH8d", *matrix(p.shape), config.lr, 1.0, *args))
            states[i] = optim._State(count, (), powers)
    if same:
        block = packet[start:]
        for _ in range(copies-1):
            packet.extend(block)


def train(optimizer, losses, max_grad_norm, verify, repeat):
    """Bind a fixed set of optimizer leaves to successive graphs, then commit once."""
    require(verify is None or isinstance(verify, GraphRun), "verify expects a GraphRun")
    limit = -1.0 if max_grad_norm is None else number("maximum norm", max_grad_norm, 0, 2.0**200)
    configs = optimizer._settings()
    config = configs[0]  # All groups share the packet slot layout.
    leaves = tuple(p._node for p in optimizer._params)
    before = optimizer._states.copy()
    steps = 0
    copies = 1
    if repeat is not None:
        copies = integer("repeat", repeat, 1, 65535)
        require(isinstance(losses, Tensor), "repeat requires a single loss tensor")
    if isinstance(losses, Tensor):
        losses = (losses,)
    for loss in losses:
        require(steps < 65535, "graph run exceeds 65,535 steps")
        require(isinstance(loss, Tensor) and loss.numel() == 1 and loss.requires_grad
                and not loss.is_leaf, "expected a differentiable scalar loss expression")
        nodes, gradients = reverse_order(loss._node)
        participants = {node for node in gradients if node.op == Op.INPUT}
        if steps == 0:
            active = [p for p in optimizer._params if p._node in participants]
            require(active and len(active) == len(participants),
                    "all differentiable inputs must belong to the optimizer")
            rules = tuple(configs[optimizer._group_for[p]] for p in active)
            states = [before.get(p, optim._State()) for p in active]
            magic = b"GTR2" if repeat is not None else b"GTR1"
            packet, size = _initial(active, states, config.slots, limit, magic)
            if repeat is not None:
                require(len(packet)+8+size+(68*len(active)+8)*copies <= _LIMIT,
                        "graph replay exceeds 512 MiB")
            prefix = {p._node: i for i, p in enumerate(active)}
        require(participants == prefix.keys(), "graph run requires the same active parameters at every step")
        ids = prefix.copy()
        expected = verify.request if verify is not None and repeat is None else None
        # GTR1 interleaves each graph with its rules. GTR2 puts the one
        # graph after the rules so every step can borrow the same bytes.
        if repeat is not None:
            _rules(packet.tail, active, states, rules, copies)
        packet.extend(struct.pack("<H", len(nodes)-len(prefix)))
        for node in nodes:
            if node not in prefix:
                frame(packet, ids, node, 0, expected=expected)
        if repeat is None:
            _rules(packet.tail, active, states, rules, 1)
        steps += copies
        require(len(packet)+8+size+8*steps <= _LIMIT, "graph replay exceeds 512 MiB")
    require(steps, "expected at least one graph step")
    request = packet.finish(steps)
    del packet
    if verify is None:
        run = GraphRun(request, _invoke(request, size+8*steps))
    else:
        require(request == verify.request, "graph training assignment differs")
        verify.verify()
        run = verify
    require(configs == optimizer._settings() and leaves == tuple(p._node for p in optimizer._params)
            and before == optimizer._states, "optimizer changed while preparing the graph run")
    prepared = [(p, state.count, state.powers) for p, state in zip(active, states, strict=True)]
    optimizer._commit(prepared, config, run.result[8*steps:], clear=True)
    return run
