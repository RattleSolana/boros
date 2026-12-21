# SPDX-License-Identifier: Apache-2.0
"""Deterministic data preparation. The Rattle programs consume the resulting bytes."""

from dataclasses import dataclass
import hashlib
from itertools import chain, pairwise
import math
import operator
import struct

from boros_run.records import require
from boros_run._resources import pack, read

MAX_ROWS = 1 << 20
MAX_EPOCHS = 1 << 20
MAX_UPDATES = 1 << 22
MODULUS = 2147483647
# Keep request buffers small even on long runs. Neither limit changes batch order.
CHUNK_BYTES = 16 << 20
CHUNK_UPDATES = 8192
LIMIT = 2.0**500


def integer(name, value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be in {low}..{high}")
    return value


def number(name, value, low=-LIMIT, high=LIMIT):
    if isinstance(value, bool):
        raise ValueError(f"invalid {name}")
    try:
        x = float(value)
    except (TypeError, OverflowError, ValueError) as exc:
        raise ValueError(f"invalid {name}") from exc
    if not low <= x <= high:
        raise ValueError(f"{name} must be finite and in [{low:g}, {high:g}]")
    return x


def csv_rows(path):
    """Read an unquoted numeric CSV as rows, with no rescaling or target conversion."""
    for i, line in enumerate(read(path, 64 << 20).decode("ascii").splitlines(), 1):
        fields = line.split(",", 8192)
        require(i <= MAX_ROWS and 1 <= len(fields) <= 8192, f"invalid CSV shape at row {i}")
        try:
            yield [float(value) for value in fields]
        except ValueError as exc:
            raise ValueError(f"invalid CSV field at row {i}") from exc


def csv_training(path, outputs, classifier):
    x, y = [], []
    count = 1 if classifier else outputs
    for i, row in enumerate(csv_rows(path), 1):
        require(count < len(row) <= 4096 + count and (not x or len(row) == len(x[0]) + count),
                f"unexpected CSV width at row {i}")
        x.append(row[:-count])
        y.append(row[-1] if classifier else row[-count:])
    require(x, "empty training CSV")
    return x, y


def rows(values, width, scale=1.0):
    """Require an actual matrix, including a one-element row for width one."""
    result = []
    for i, row in enumerate(values, 1):
        require(i <= MAX_ROWS, "too many rows")
        try:
            require(not isinstance(row, (str, bytes)) and len(row) == width,
                    f"expected {width} values at row {i}")
            row = [float(x) / scale for x in row]
        except (TypeError, OverflowError, ValueError) as exc:
            raise ValueError(f"expected {width} numeric values at row {i}") from exc
        require(len(row) == width and all(abs(x) <= LIMIT for x in row),
                f"nonfinite or out-of-range value at row {i}")
        result.append(pack(row))
    require(result, "expected at least one row")
    return tuple(result)


def _one_hot(label, width):
    return bytes(label * 8) + struct.pack("<d", 1.0) + bytes((width-label-1) * 8)


def classes(labels, width):
    if type(labels) in (bytes, bytearray, memoryview):
        view = memoryview(labels)
        if view.ndim == 1 and view.format == "B":
            require(len(view) <= MAX_ROWS, "too many labels")
            # Validate and encode the same snapshot, including read-only views
            # of a mutable bytearray. No other dtype bypasses number().
            ids = view if type(view.obj) is bytes else view.tobytes()
            used = set(ids)
            require(not used or max(used) < width, "class label outside output width")
            options = {i: _one_hot(i, width) for i in used}
            return tuple(map(options.__getitem__, ids))
    options = {}
    result = []
    for i, label in enumerate(labels, 1):
        require(i <= MAX_ROWS, "too many labels")
        if type(label) is int and label in options:
            result.append(options[label])
            continue
        label = number("class label", label, 0, width-1)
        require(label.is_integer(), f"expected an integer label at row {i}")
        label = int(label)
        if label not in options:
            options[label] = _one_hot(label, width)
        result.append(options[label])
    return tuple(result)


def sequence(state):
    while True:
        state = 48271 * state % MODULUS
        yield state


def initialize(widths, seed):
    """Uniform weights at scale 1/sqrt(fan-in), with all biases initially zero."""
    stream = sequence(seed)
    result = bytearray()
    for k, n in pairwise(widths):
        result.extend(b"BOROSLN1" + bytes([k, n]))
        denom = (2**30) * math.sqrt(k)
        result.extend(pack([(next(stream) - 2**30) / denom for _ in range(k*n)])
                      if seed else bytes(8*k*n))
        result.extend(bytes(8*n))
    return bytes(result)


def order(count, epoch, shuffle_seed):
    indexes = list(range(count))
    if shuffle_seed is not None:
        rng = sequence(shuffle_seed + epoch)
        for i in range(count - 1, 0, -1):
            j = next(rng) % (i + 1)
            indexes[i], indexes[j] = indexes[j], indexes[i]
    return indexes


@dataclass(frozen=True, slots=True)
class Phase:
    epochs: int
    lr: float
    batch_size: int
    shuffle_seed: int | None

    def __post_init__(self):
        integer("epochs", self.epochs, 1, MAX_EPOCHS)
        integer("batch size", self.batch_size, 1, 4096)
        if self.shuffle_seed is not None:
            integer("shuffle seed", self.shuffle_seed, 1, MODULUS - MAX_EPOCHS)
        object.__setattr__(self, "lr", number("learning rate", self.lr, 0))

    def updates(self, count):
        return self.epochs * ((count + self.batch_size - 1) // self.batch_size)


def merge(phases, phase):
    if phases:
        last = phases[-1]
        if (last.lr.hex(), last.batch_size, last.shuffle_seed) == (
                phase.lr.hex(), phase.batch_size, phase.shuffle_seed):
            phase = Phase(last.epochs + phase.epochs, phase.lr, phase.batch_size, phase.shuffle_seed)
            phases = phases[:-1]
    return (*phases, phase)


@dataclass(frozen=True, slots=True)
class _ByteRows:
    """An immutable flat snapshot. Create row views only when consumed."""

    _flat: memoryview
    width: int

    def __len__(self):
        return len(self._flat) // self.width

    def __iter__(self):
        flat, width = self._flat, self.width
        for i in range(0, len(flat), width):
            yield flat[i:i+width]

    def __getitem__(self, key):
        if isinstance(key, slice):
            return tuple(self[i] for i in range(*key.indices(len(self))))
        i = operator.index(key)
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError("feature row out of range")
        return self._flat[i*self.width:(i+1)*self.width]

    def batch(self, start, end):
        return self._flat[start*self.width:end*self.width]


def feature_rows(values, model):
    """Keep contiguous unsigned-byte images compact when the divisor is exactly 255."""
    width = model.widths[0]
    if model._wide and model.scale == 255.0:
        try:
            buf = memoryview(values)
        except TypeError:
            buf = None
        if buf is not None and buf.format == "B" and buf.ndim == 2 and buf.c_contiguous:
            count, columns = buf.shape
            integer("row count", count, 1, MAX_ROWS)
            require(columns == width, f"expected {width} feature columns")
            # A read-only view alone can still have a mutable backing object.
            flat = buf.cast("B") if type(buf.obj) is bytes else memoryview(buf.tobytes())
            return _ByteRows(flat, width), True
    return rows(values, width, model.scale), False


@dataclass(frozen=True, slots=True, init=False, repr=False, eq=False)
class Dataset:
    """Immutable feature and target rows. Create one with model.prepare(x, y)."""

    k: int
    n: int
    x: tuple | _ByteRows
    y: tuple
    packed: bool
    count: int
    digest: str
    table: bytes | None
    _format: tuple

    @staticmethod
    def _layout(model):
        return (model.widths[0], model.widths[-1], model.scale, model.classifier, model._wide)

    def __init__(self, features, targets, model, *, cache=False):
        k, n = model.widths[0], model.widths[-1]
        x, packed = feature_rows(features, model)
        y = classes(targets, n) if model.classifier else rows(targets, n)
        count = len(x)
        require(len(y) == count, "expected one target per feature row")
        table = None
        if model._wide:
            header = struct.pack("<IHHB", count, k, n, packed)
            h = hashlib.sha256(b"Boros/DenseData/v2\0" + header)
            # Cache only reusable indexed requests. Expanded replay still
            # builds batches from the original rows and regenerated order.
            if cache and count <= 65535 and count * (len(x[0])+len(y[0])) <= (96 << 20):
                table = b"".join(chain.from_iterable(zip(x, y, strict=True)))
        else:
            h = hashlib.sha256(b"Boros/DenseData/v1\0" + struct.pack("<IBB", count, k, n))
        if table is None:
            for features, target in zip(x, y, strict=True):
                h.update(features)
                h.update(target)
        else:
            h.update(table)
        for name, value in (
            ("k", k), ("n", n), ("x", x), ("y", y), ("packed", packed),
            ("count", count), ("digest", h.hexdigest()), ("table", table),
            ("_format", self._layout(model)),
        ):
            object.__setattr__(self, name, value)

    def __len__(self):
        return self.count

    def __repr__(self):
        return f"Dataset(rows={self.count}, inputs={self.k}, outputs={self.n}, packed={self.packed})"

    @classmethod
    def resolve(cls, x, y, model):
        if type(x) is cls:
            require(y is None, "a prepared dataset already includes its targets")
            require(x._format == cls._layout(model), "dataset and model formats differ")
            return x
        require(x is not None and y is not None, "expected features and targets")
        return cls(x, y, model)

    def prefer_indexed(self, phases, updates):
        if self.count > 65535 or updates > 8192:
            return False
        visits = self.count * sum(phase.epochs for phase in phases)
        row_bytes = (self.k + self.n) * 8
        indexed = 12 + self.count * row_bytes + visits * 2 + updates * 10
        expanded = 8 + visits * row_bytes + updates * 12
        return indexed < expanded

    def indexed(self, initial, depth, phases, start_epoch, permutation):
        """Serialize the dataset once and preserve the exact per-phase row order."""
        count = sum(p.updates(self.count) for p in phases)
        header = struct.pack("<4sBBHHBB", b"IDX1", depth, 0, count, self.count, self.k, self.n)
        request = bytearray(header + initial)
        for x, y in zip(self.x, self.y, strict=True):
            request.extend(x)
            request.extend(y)
        epoch = start_epoch
        for phase in phases:
            if phase.shuffle_seed is None:
                indices = struct.pack(f"<{self.count}H", *range(self.count)) * phase.epochs
            else:
                indices = permutation(self.count, phase.epochs, phase.shuffle_seed + epoch)
            m = phase.batch_size
            step = struct.pack("<BBd", m, 0, phase.lr / m)
            tail = self.count % m
            last = struct.pack("<BBd", tail, 0, phase.lr / tail) if tail else step
            for start in range(0, len(indices), 2 * self.count):
                end = start + 2 * self.count
                for i in range(start, end, 2 * m):
                    stop = min(end, i + 2 * m)
                    request.extend(last if stop == end else step)
                    request.extend(indices[i:stop])
            epoch += phase.epochs
        return bytes(request)

    def replay_indexed(self, initial, depth, phases, start_epoch, claim):
        """Rebuild IVR1 from the original rows, independently of the trainer and PRM1."""
        updates = sum(p.updates(self.count) for p in phases)
        packet = bytearray(struct.pack("<4sI", b"IVR1", len(claim)))
        packet.extend(claim)
        packet.extend(struct.pack("<4sBBHHBB", b"IDX1", depth, 0, updates,
                                  self.count, self.k, self.n))
        packet.extend(initial)
        for x, y in zip(self.x, self.y, strict=True):
            packet.extend(x)
            packet.extend(y)
        for ids, rate in self._batches(phases, start_epoch):
            packet.extend(struct.pack(f"<BBd{len(ids)}H", len(ids), 0, rate, *ids))
        return packet

    def _batches(self, phases, start_epoch):
        epoch = start_epoch
        for phase in phases:
            for _ in range(phase.epochs):
                indices = order(self.count, epoch, phase.shuffle_seed)
                epoch += 1
                for i in range(0, self.count, phase.batch_size):
                    ids = indices[i:i + phase.batch_size]
                    yield ids, phase.lr / len(ids)

    def chunks(self, phases, start_epoch):
        """Yield consecutive wire frames. Every frame has its own true batch size."""
        frames = bytearray()
        count = 0
        for ids, rate in self._batches(phases, start_epoch):
            length = 12 + len(ids) * (self.k + self.n) * 8
            if count == CHUNK_UPDATES or (count and len(frames) + length > CHUNK_BYTES):
                yield count, bytes(frames)
                frames = bytearray()
                count = 0
            frames.extend(struct.pack("<4Bd", len(ids), self.k, self.n, 0, rate))
            for j in ids:
                frames.extend(self.x[j])
            for j in ids:
                frames.extend(self.y[j])
            count += 1
        if count:
            yield count, bytes(frames)
