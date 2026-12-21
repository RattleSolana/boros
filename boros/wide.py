# SPDX-License-Identifier: Apache-2.0
"""Dense v2 transport. Numerical model operations execute in checked Rattle programs."""

from array import array
from dataclasses import dataclass
from itertools import chain, islice, pairwise
import math
import struct
import sys

from boros_run.records import digest, require
from . import optim, runtime
from ._transport import Packet
from .data import LIMIT, feature_rows, number, order, sequence

MAX_PACKET = 512 << 20
MAX_STATE = 192 << 20
MAX_TABLE = 96 << 20
MAX_STEPS = 65535
MAX_INDEX = 65535
MAX_WORK = 400_000_000_000  # Approximate forward multiply-adds per invocation.
HEADER = struct.Struct("<4s4B4H")
UPDATE = struct.Struct("<H8d")


@dataclass(frozen=True, slots=True)
class Block:
    layer: int
    field: str
    slot: int
    rows: int
    cols: int
    start: int
    end: int


def layout(widths, slots):
    """Parameter-major order, with optimizer tensors immediately after each value."""
    pos = 0
    for layer, (k, n) in enumerate(pairwise(widths), 1):
        for field, rows in (("weight", k), ("bias", 1)):
            for slot in range(slots + 1):
                end = pos + 8 * rows * n
                yield Block(layer, field, slot, rows, n, pos, end)
                pos = end


def size(widths, slots):
    result = 8 * (slots + 1) * sum((k+1)*n for k, n in pairwise(widths))
    require(result <= MAX_STATE, "parameters and optimizer state exceed 192 MiB")
    return result


def initialize(widths, seed, slots):
    size(widths, slots)
    values = sequence(seed)
    data = bytearray()
    for k, n in pairwise(widths):
        if seed:
            divisor = (2**30) * math.sqrt(k)
            weights = array("d", ((next(values) - 2**30) / divisor for _ in range(k*n)))
            if sys.byteorder != "little":
                weights.byteswap()
            data.extend(memoryview(weights).cast("B"))
        else:
            data.extend(bytes(k*n*8))
        data.extend(bytes((k*n*slots + n*(1+slots))*8))
    return bytes(data)


def validate(state, widths, slots):
    require(len(state) == size(widths, slots), "incorrect dense state size")
    buf = memoryview(state)
    for block in layout(widths, slots):
        low = 0.0 if block.slot == 2 else -LIMIT
        for (value,) in struct.iter_unpack("<d", buf[block.start:block.end]):
            require(low <= value <= LIMIT, "invalid dense parameters or optimizer state")
    return state


def values(state, widths, slots):
    if not slots:
        return state
    view = memoryview(state)
    return b"".join(view[b.start:b.end] for b in layout(widths, slots) if not b.slot)


def _framed(state, widths, slots, *, inference=False):
    require(len(state) == size(widths, slots), "incorrect dense state size")
    data = bytearray()
    view = memoryview(state)
    for block in layout(widths, slots):
        if block.slot == 0 and block.field == "weight":
            data.extend(struct.pack("<HH", block.rows, block.cols))
        if block.slot == 0 or not inference:
            data.extend(view[block.start:block.end])
    return data


def _batches(data, phases, start_epoch, replay):
    """Use the checked shuffler when possible. Replay reconstructs each order separately."""
    epoch = start_epoch
    for phase in phases:
        step = phase.batch_size
        left = phase.epochs
        while left:
            if not replay and phase.shuffle_seed is not None and data.count <= MAX_INDEX:
                count = min(left, 8192, max(1, (2 << 20) // data.count))
                indices = runtime.permutation(data.count, count, phase.shuffle_seed + epoch)
                for a in range(0, len(indices), 2*data.count):
                    end = a + 2*data.count
                    for i in range(a, end, 2*step):
                        buf = indices[i:min(end, i+2*step)]
                        yield phase.lr, struct.unpack(f"<{len(buf)//2}H", buf)
            else:
                count = 1
                indices = order(data.count, epoch, phase.shuffle_seed)
                for i in range(0, data.count, step):
                    yield phase.lr, indices[i:i+step]
            left -= count
            epoch += count


class _Rows:
    """Write uncached indexed tables in the same feature/target row order as the digest."""

    def __init__(self, data, width):
        self.data, self.width = data, width

    def __len__(self):
        return self.data.count * self.width

    def __iter__(self):
        pairs = zip(self.data.x, self.data.y, strict=True)
        fields = chain.from_iterable(pairs)
        block = 2 * min(1024, max(1, (512 << 10) // self.width))
        while part := b"".join(islice(fields, block)):
            yield part


def _chunks(model, data, phases, epoch, completed, replay, expanded):
    """Return materialized tables for callers that need a complete wire image."""
    for table, steps, count, rows in _sections(model, data, phases, epoch, completed, replay, expanded):
        if isinstance(table, _Rows):
            table = Packet(table).materialize()
        yield table, steps, count, rows


def _sections(model, data, phases, epoch, completed, replay, expanded):
    """Bound the working set without splitting an update or resetting the optimizer."""
    slots = model.optimizer.slots
    width = len(data.x[0]) + len(data.y[0])
    work = sum(k*n for k, n in pairwise(model.widths))
    room = MAX_PACKET - 2*size(model.widths, slots) - 4*(len(model.widths)-1) - 24
    capacity = min(MAX_INDEX, min(MAX_TABLE, room) // width)
    indexed = not expanded and data.count <= capacity
    coeffs = optim.coefficients(model.optimizer, completed)
    table = bytearray()
    if indexed:
        table = data.table if data.table is not None else _Rows(data, width)
    count = visits = 0
    steps = bytearray()
    for lr, ids in _batches(data, phases, epoch, replay):
        m = len(ids)
        require(indexed or UPDATE.size + (width+2)*m <= room,
                "batch exceeds packet capacity, decrease the batch size")
        length = len(table) + len(steps) + UPDATE.size + 2*m + (0 if indexed else width*m)
        if count and (count >= MAX_STEPS or (not indexed and visits + m > capacity)
                      or length > room or (visits + m) * work > MAX_WORK):
            yield table, steps, count, data.count if indexed else visits
            steps = bytearray()
            count = visits = 0
            if not indexed:
                table = bytearray()
        if not indexed:
            # Assign each selected row its own position, preserving repeats.
            for j in ids:
                table.extend(data.x[j])
                table.extend(data.y[j])
            ids = range(visits, visits+m)
        reduction = m * (data.n if model.loss == "mse" else 1)
        rate = lr if slots else lr / reduction
        steps.extend(UPDATE.pack(m, rate, 1.0 / reduction, *next(coeffs)))
        steps.extend(struct.pack(f"<{m}H", *ids))
        count += 1
        visits += m
    if count:
        yield table, steps, count, data.count if indexed else visits


def execute(model, initial, data, phases, epoch, completed, *, claim=None, differences=False,
            expanded=False):
    current = initial
    remaining = sum(p.updates(data.count) for p in phases)
    slots = model.optimizer.slots
    programs = {}
    chunks = _sections(model, data, phases, epoch, completed, claim is not None, expanded)
    for table, steps, count, rows in chunks:
        remaining -= count
        final = claim is not None and remaining == 0
        prefix = ()
        name = "dense_net"
        if final:
            require(len(claim) == len(current), "claim and initial state sizes differ")
            name = "dense_diff" if differences else "dense_verify"
            prefix = (struct.pack("<4sI", b"DIF2" if differences else b"DVR2", len(claim)), claim)
        header = HEADER.pack(b"DTR2", len(model.widths)-1, slots, model.loss == "cross_entropy",
                             data.packed, data.k, data.n, count, rows)
        packet = Packet(*prefix, header, _framed(current, model.widths, slots), table, steps)
        require(len(packet) <= MAX_PACKET, "training batch exceeds packet capacity")
        if name not in programs:
            programs[name] = runtime.executable(name)
        result = runtime.invoke(programs[name], packet)
        if final and not differences:
            require(not result, "unexpected verifier output")
            return claim
        require(len(result) == len(current), "unexpected state or difference mask length")
        current = result
    require(remaining == 0, "incomplete dense schedule")
    return current


def predict(model, features, method, reference=None, *, prepared=False, state=None):
    """Only send parameter values for inference. Slots cannot affect the scores."""
    rows, packed = features if prepared else feature_rows(features, model)
    k, n = model.widths[0], model.widths[-1]
    binary = runtime.executable("dense_predict")
    layers = _framed(model.state_bytes if state is None else state, model.widths,
                     model.optimizer.slots, inference=True)
    refs = bytearray()
    if method == 4:
        for i, v in enumerate(reference):
            require(i < len(rows), "too many reference labels")
            label = number("class label", v, 0, n-1)
            require(label.is_integer(), "expected an integer class label")
            refs.extend(struct.pack("<H", int(label)))
        require(len(refs) == 2*len(rows), "expected one reference label per row")
    result = []
    correct = 0
    # Keep the combined activation stack reasonable on wide models.
    batch = min(4096, max(1, (4 << 20) // max(model.widths)))
    for start in range(0, len(rows), batch):
        end = min(len(rows), start+batch)
        count = end-start
        part = rows.batch(start, end) if packed else b"".join(rows[start:end])
        targets = refs[2*start:2*end]
        header = struct.pack("<4s4BHH", b"DPR2", len(model.widths)-1, 0, method, packed, k, count)
        raw = runtime.invoke(binary, Packet(header, targets, layers, part))
        if method < 3:
            require(len(raw) == 8*n*count, "unexpected score length")
            result.extend(list(row) for row in struct.iter_unpack(f"<{n}d", raw))
        else:
            require(len(raw) == 2*(count+1), "unexpected label count")
            *labels, hits = struct.unpack(f"<{count+1}H", raw)
            require(max(labels) < n and hits <= count, "invalid decision output")
            refs_batch = struct.iter_unpack("<H", targets)
            matches = sum(a == b[0] for a, b in zip(labels, refs_batch, strict=method == 4))
            require(matches == hits, "classification count differs from the checked labels")
            result.extend(labels)
            correct += hits
    return (result, correct) if method >= 3 else result


def explain(mask, candidate, model, limit):
    """Translate the checked mask into parameter names and optimizer locations."""
    require(len(mask) == len(candidate), "wrong difference mask length")
    expected = bytes(a ^ b for a, b in zip(mask, candidate, strict=True))
    changes = []
    bits = count = 0
    for block in layout(model.widths, model.optimizer.slots):
        for pos in range(block.start, block.end):
            value = mask[pos]
            if not value:
                continue
            bits += value.bit_count()
            count += 1
            if len(changes) >= limit:
                continue
            index, byte = divmod(pos - block.start, 8)
            row, col = divmod(index, block.cols)
            slot = ("value", "first_moment", "second_moment")[block.slot]
            if block.slot and model.optimizer.slots == 1:
                slot = "velocity"
            item = {
                "byte_offset": pos, "mask": f"{value:08b}",
                "expected_byte": f"{expected[pos]:08b}", "submitted_byte": f"{candidate[pos]:08b}",
                "layer": block.layer, "field": block.field, "slot": slot, "output": col,
                "bits_in_value": [8*byte+b for b in range(8) if value & (1 << b)],
                "expected_value": repr(struct.unpack_from("<d", expected, pos-byte)[0]),
                "submitted_value": repr(struct.unpack_from("<d", candidate, pos-byte)[0]),
            }
            if block.field == "weight":
                item["input"] = row
            changes.append(item)
    return {
        "match": count == 0, "size": len(mask), "changed_bits": bits, "changed_bytes": count,
        "changes": changes, "omitted_bytes": count-len(changes),
        "expected_sha256": digest(expected), "submitted_sha256": digest(candidate),
        "mask_sha256": digest(mask),
    }
