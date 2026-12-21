# SPDX-License-Identifier: Apache-2.0
"""Variable-length, time-major sequences for recurrent modules."""

from array import array
from dataclasses import dataclass
from itertools import accumulate, islice, pairwise

from boros_run.records import require
from ... import _layout
from ..._mask import Mask
from ...data import integer, number
from ...tensor import Tensor, cat


def _items(values, name, limit):
    # Never trust an iterable's length hint or exhaust an unbounded source.
    require(not isinstance(values, (str, bytes, dict, set, frozenset, Mask, Tensor)),
            f"expected an ordered sequence of {name}")
    try:
        items = tuple(islice(values, limit+1))
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"expected a sequence of {name}") from exc
    require(0 < len(items) <= limit, f"expected 1..{limit} {name}")
    return items


def _vector(values, name, maximum, count=None, minimum=1):
    if isinstance(values, Tensor):
        require(values.ndim == 1 and not values.requires_grad,
                f"{name} must be a detached vector")
        values = values.tolist()
        require(all(v.is_integer() for v in values), f"expected integral {name}")
        values = map(int, values)
    items = _items(values, name, count or 4096)
    require(count is None or len(items) == count, f"expected {count} {name}")
    return tuple(integer(name, v, minimum, maximum) for v in items)


@dataclass(frozen=True, slots=True, init=False, eq=False)
class PackedSequence:
    """Valid rows in time order. The active batch is a sorted prefix at each step.

    Store checked metadata as tuples. The public tensor properties return snapshots,
    so editing a returned index vector cannot change the routing of later calls.
    """

    data: Tensor
    _sizes: tuple
    _order: tuple | None
    _inverse: tuple | None

    def __init__(self, data, batch_sizes, sorted_indices=None, unsorted_indices=None):
        require(isinstance(data, Tensor) and data.ndim >= 1, "expected packed tensor rows")
        sizes = _vector(batch_sizes, "batch sizes", data.shape[0])
        require(sum(sizes) == data.shape[0] and all(a >= b for a, b in pairwise(sizes)),
                "batch sizes must be nonincreasing and sum to the packed row count")
        n = sizes[0]
        order = inverse = None
        if sorted_indices is not None:
            order = _vector(sorted_indices, "sorted indices", n-1, n, 0)
            require(len(set(order)) == n, "sorted indices must be a permutation")
            inverse = tuple(sorted(range(n), key=order.__getitem__))
        if unsorted_indices is not None:
            require(_vector(unsorted_indices, "unsorted indices", n-1, n, 0) == inverse,
                    "unsorted indices must invert the sorted indices")
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "_sizes", sizes)
        object.__setattr__(self, "_order", order)
        object.__setattr__(self, "_inverse", inverse)

    @property
    def batch_sizes(self):
        return Tensor(self._sizes)

    @property
    def sorted_indices(self):
        return None if self._order is None else Tensor(self._order)

    @property
    def unsorted_indices(self):
        return None if self._inverse is None else Tensor(self._inverse)

    def with_data(self, data):
        """Replace the packed payload while preserving all sequence boundaries."""
        return PackedSequence(data, self._sizes, self._order, self._inverse)


def _plan(lengths, enforce_sorted):
    require(type(enforce_sorted) is bool, "enforce_sorted must be boolean")
    require(sum(lengths) <= 4096, "packed sequence exceeds 4,096 rows")
    order = tuple(sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True))
    if enforce_sorted:
        require(order == tuple(range(len(lengths))), "lengths must be nonincreasing")
    sizes = []
    active = len(order)
    for t in range(lengths[order[0]]):
        while lengths[order[active-1]] <= t:
            active -= 1
        sizes.append(active)
    return tuple(sizes), None if enforce_sorted else order


def _positions(sizes, order):
    # Each packed row corresponds to exactly one original (time, batch) pair.
    for t, active in enumerate(sizes):
        for j in range(active):
            yield t, j if order is None else order[j]


def _rows(sizes, order, batch_first, length):
    batch = sizes[0]
    return [i*length+t if batch_first else t*batch+i for t, i in _positions(sizes, order)]


def pack_padded_sequence(input, lengths, batch_first=False, enforce_sorted=True):
    """Gather valid prefixes of a padded tensor. Each sequence must be nonempty."""
    require(isinstance(input, Tensor) and input.ndim >= 2, "expected time and batch axes")
    require(type(batch_first) is bool, "batch_first must be boolean")
    length, batch = input.shape[:2][::-1] if batch_first else input.shape[:2]
    lengths = _vector(lengths, "lengths", length, batch)
    sizes, order = _plan(lengths, enforce_sorted)
    rows = _rows(sizes, order, batch_first, length)
    tail = input.shape[2:]
    shape = _layout.shape((len(rows), *tail))
    offsets = _layout.select_map((length*batch, *tail), 0, rows)
    return PackedSequence(input._route(shape, offsets), sizes, order)


def _sequences(sequences):
    items = _items(sequences, "sequences", 4096)
    require(all(isinstance(x, Tensor) and x.ndim >= 1 for x in items),
            "expected sequence tensors with a time axis")
    return items, tuple(x.shape[0] for x in items)


def pack_sequence(sequences, enforce_sorted=True):
    """Pack a list of tensors of shape (time, ...) without allocating padding."""
    items, lengths = _sequences(sequences)
    sizes, order = _plan(lengths, enforce_sorted)
    starts = tuple(accumulate(lengths, initial=0))
    rows = [starts[i]+t for t, i in _positions(sizes, order)]
    return PackedSequence(cat(items).index_select(0, rows), sizes, order)


def _pad_rows(data, rows, batch, length, batch_first, padding_value):
    value = number("padding value", padding_value)
    leading = (batch, length) if batch_first else (length, batch)
    tail = data.shape[1:]
    shape = _layout.shape((*leading, *tail))
    offsets = _layout.select_map((length*batch, *tail), 0, rows)
    output = data._route(shape, offsets, reduce=True)
    if value:
        padding = array("d", [value]) * (length*batch)
        for row in rows:
            padding[row] = 0.
        output = output + Tensor._leaf(leading + (1,)*len(tail), padding.tobytes())
    return output


def pad_sequence(sequences, batch_first=False, padding_value=0., padding_side="right"):
    """Stack sequences in caller order with left or right padding."""
    require(type(batch_first) is bool, "batch_first must be boolean")
    require(padding_side in ("left", "right"), "padding_side must be left or right")
    items, lengths = _sequences(sequences)
    require(sum(lengths) <= 4096, "sequence list exceeds 4,096 rows")
    batch, length = len(items), max(lengths)
    rows = []
    for i, n in enumerate(lengths):
        start = length-n if padding_side == "left" else 0
        rows.extend(i*length+t if batch_first else t*batch+i for t in range(start, start+n))
    return _pad_rows(cat(items), rows, batch, length, batch_first, padding_value)


def pad_packed_sequence(sequence, batch_first=False, padding_value=0., total_length=None):
    """Restore caller order. Return a right-padded tensor and original lengths."""
    require(isinstance(sequence, PackedSequence), "expected a PackedSequence")
    require(type(batch_first) is bool, "batch_first must be boolean")
    sizes, order = sequence._sizes, sequence._order
    length, batch = len(sizes), sizes[0]
    if total_length is not None:
        length = integer("total length", total_length, length, 4096)
    rows = _rows(sizes, order, batch_first, length)
    output = _pad_rows(sequence.data, rows, batch, length, batch_first, padding_value)
    lengths = [0]*batch
    for _, i in _positions(sizes, order):
        lengths[i] += 1
    return output, Tensor(lengths)


def unpack_sequence(packed_sequences):
    """Return each sequence in caller order without materializing padding."""
    require(isinstance(packed_sequences, PackedSequence), "expected a PackedSequence")
    sizes = packed_sequences._sizes
    rows = [[] for _ in range(sizes[0])]
    for row, (_, i) in enumerate(_positions(sizes, packed_sequences._order)):
        rows[i].append(row)
    return [packed_sequences.data.index_select(0, indices) for indices in rows]
