# SPDX-License-Identifier: Apache-2.0
"""Boolean masks backed by bytes or live, non-differentiable graph flags."""

from array import array
from dataclasses import dataclass
import math

from boros_run.records import require
from . import _layout
from ._graph import is_grad_enabled
from .data import integer, number

boolean = "bool"
_NOT = bytes([1, 0]) + bytes(254)


def is_boolean(data):
    if isinstance(data, Mask) or str(getattr(data, "dtype", "")) in ("bool", "torch.bool"):
        return True
    while isinstance(data, (tuple, list)) and data:
        data = data[0]
    return type(data) is bool


def _axes_pair(shape, dim):
    require(len(shape) >= 2, "a triangular mask requires at least two dimensions")
    require(type(dim) is int, "expected an integer diagonal")
    return shape[-2:]


@dataclass(frozen=True, slots=True, init=False, repr=False, eq=False)
class Mask:
    """A boolean array for visibility and indexing. It never requires gradients."""

    shape: tuple[int, ...]
    _data: bytes | None
    _flags: object | None
    _inverted: bool
    dtype = boolean
    device = "cpu"
    requires_grad = False

    def __init__(self, data, *, inferred=False):
        if isinstance(data, Mask):
            if data._flags is not None and not is_grad_enabled():
                data = self._make(data.shape, data._bits)
            object.__setattr__(self, "shape", data.shape)
            object.__setattr__(self, "_data", data._data)
            object.__setattr__(self, "_flags", data._flags)
            object.__setattr__(self, "_inverted", data._inverted)
            return
        object.__setattr__(self, "_flags", None)
        object.__setattr__(self, "_inverted", False)
        np = _layout.numpy_array(data)
        if np is not None and data.dtype.kind == "b":
            # A bool view of arbitrary bytes can encode True as e.g. 0xff.
            dims = data.shape
            bits = data.astype(np.uint8, order="C").tobytes()
            require(len(bits) == math.prod(dims), "mask size mismatch")
            object.__setattr__(self, "shape", dims)
            object.__setattr__(self, "_data", bits)
            return
        if hasattr(data, "tolist"):
            data = data.tolist()
        out = bytearray()
        shape = []
        depth = None

        def visit(value, axis):
            nonlocal depth
            if isinstance(value, (tuple, list, range)):
                require(axis < 8 and (depth is None or depth > axis), "invalid mask rank")
                n = integer("dimension", len(value), 1, 4096)
                if len(shape) == axis:
                    shape.append(n)
                    require(math.prod(shape) <= _layout.MAX_CELLS, "mask is too large")
                require(n == shape[axis], "expected rectangular mask data")
                for item in value:
                    visit(item, axis+1)
            else:
                require(axis == len(shape), "expected rectangular mask data")
                depth = axis
                if type(value) is not bool:
                    # Only the first leaf was checked to infer a mask.
                    require(not inferred or is_boolean(value),
                            "expected only booleans, use dtype=bool to convert numbers")
                    value = bool(number("mask", value))
                out.append(value)

        visit(data, 0)
        object.__setattr__(self, "shape", _layout.shape(shape))
        object.__setattr__(self, "_data", bytes(out))

    @classmethod
    def _make(cls, shape, bits):
        shape = _layout.shape(shape)
        require(len(bits) == math.prod(shape), "mask size mismatch")
        obj = object.__new__(cls)
        object.__setattr__(obj, "shape", shape)
        object.__setattr__(obj, "_data", bytes(bits))
        object.__setattr__(obj, "_flags", None)
        object.__setattr__(obj, "_inverted", False)
        return obj

    @classmethod
    def _live(cls, flags, inverted=False):
        require(not flags.requires_grad, "mask flags cannot require gradients")
        obj = object.__new__(cls)
        object.__setattr__(obj, "shape", flags.shape)
        object.__setattr__(obj, "_data", None)
        object.__setattr__(obj, "_flags", flags)
        object.__setattr__(obj, "_inverted", inverted)
        return obj

    @property
    def _bits(self):
        # A host consumer takes a snapshot. Keep the live expression intact
        # so a later optimizer.run can still reevaluate the same comparison.
        if self._data is not None:
            return self._data
        bits = bytes(map(int, memoryview(self._flags._node.read()).cast("d")))
        return bits.translate(_NOT) if self._inverted else bits

    def _tensor(self, *, invert=False):
        # Defer negation so selecting both sides of a comparison only needs
        # one complement. Repeated inversions need no new tensor storage.
        from .tensor import Tensor, _constant
        if self._flags is not None:
            # A no_grad expression must keep its old value if it later meets
            # the same trainable leaf through a different, recorded edge.
            flags = self._flags if is_grad_enabled() else self._flags.detach()
            if self._inverted == invert:
                return flags
            return _constant(self.shape, 1.) - flags
        bits = self._data.translate(_NOT) if invert else self._data
        return Tensor._leaf(self.shape, array("d", map(float, bits)).tobytes())

    def __eq__(self, other):
        if type(other) is not type(self):
            return NotImplemented
        return self is other or (self.shape == other.shape and self._bits == other._bits)

    def __hash__(self):
        return hash((self.shape, self._bits))

    @property
    def ndim(self):
        return len(self.shape)

    def numel(self):
        return math.prod(self.shape)

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __len__(self):
        if not self.ndim:
            raise TypeError("a scalar has no length")
        return self.shape[0]

    def __repr__(self):
        show = repr(self.tolist()) if self.numel() <= 24 else f"shape={self.shape}"
        return f"Mask({show})"

    def item(self):
        require(self.numel() == 1, "item() requires exactly one value")
        return bool(self._bits[0])

    def __bool__(self):
        return self.item()

    def tolist(self):
        return self.item() if not self.ndim else memoryview(self._bits).cast("?", self.shape).tolist()

    def numpy(self):
        """Return an independent NumPy boolean array."""
        return self.__array__()

    def __array__(self, dtype=None, copy=None):
        return _layout.numpy_export(self._bits, self.shape, "?", dtype, copy)

    def reshape(self, *shape):
        dims = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        if -1 in dims:
            require(dims.count(-1) == 1, "only one dimension can be inferred")
            known = math.prod(_layout.shape(d for d in dims if d != -1))
            dims = tuple(self.numel() // known if d == -1 else d for d in dims)
        if self._flags is not None and is_grad_enabled():
            return self._live(self._flags.reshape(dims), self._inverted)
        return self._make(dims, self._bits)

    view = reshape

    def __getitem__(self, key):
        shape, steps, start = _layout.basic(self.shape, key)
        if self._flags is not None and is_grad_enabled():
            return self._live(self._flags._strided(shape, steps, start), self._inverted)
        return self._take(shape, _layout.offsets(shape, steps, start))

    def _take(self, shape, offsets):
        bits = self._bits
        return self._make(shape, bytes(bits[i] for i in memoryview(offsets).cast("I")))

    def expand(self, *shape):
        dims = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        diff = len(dims) - self.ndim
        require(diff >= 0, "mask shape mismatch")
        dims = _layout.shape(self.shape[i-diff] if d == -1 and i >= diff else d
                             for i, d in enumerate(dims))
        if self.shape == dims:
            return self if is_grad_enabled() or self._flags is None else self._make(dims, self._bits)
        require(_layout.broadcast(self.shape, dims) == dims, "mask shape mismatch")
        if self._flags is not None and is_grad_enabled():
            return self._live(self._flags._broadcast_to(dims), self._inverted)
        if self.numel() == 1:
            return self._make(dims, self._bits*math.prod(dims))
        if self.shape == dims[-self.ndim:]:
            return self._make(dims, self._bits*(math.prod(dims)//self.numel()))
        return self._take(dims, _layout.expanded(self.shape, dims))

    def __invert__(self):
        if self._flags is not None and is_grad_enabled():
            return self._live(self._flags, not self._inverted)
        return self._make(self.shape, self._bits.translate(_NOT))

    def _combine(self, other, op):
        require(isinstance(other, Mask), "expected a boolean mask")
        shape = _layout.broadcast(self.shape, other.shape)
        if is_grad_enabled() and (self._flags is not None or other._flags is not None):
            # Apply De Morgan's law to OR. Both operands remain binary flags.
            invert = op is int.__or__
            return self._live(self._tensor(invert=invert)*other._tensor(invert=invert), invert)
        a = self.expand(shape)._bits
        b = other.expand(shape)._bits
        return self._make(shape, bytes(map(op, a, b)))

    def __and__(self, other):
        return self._combine(other, int.__and__)

    def __or__(self, other):
        return self._combine(other, int.__or__)

    def tril(self, diagonal=0):
        m, n = _axes_pair(self.shape, diagonal)
        return self & triangular(m, n, diagonal)

    def triu(self, diagonal=0):
        m, n = _axes_pair(self.shape, diagonal)
        return self & ~triangular(m, n, diagonal-1)


def triangular(m, n, diagonal=0):
    """Visible positions for an upper-left aligned causal mask."""
    shape = _layout.shape((m, n))
    data = bytearray()
    for i in range(m):
        width = min(n, max(0, i+1+diagonal))
        data.extend(b"\x01"*width)
        data.extend(bytes(n-width))
    return Mask._make(shape, data)
