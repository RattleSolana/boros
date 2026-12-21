# SPDX-License-Identifier: Apache-2.0
"""Detached host masks. The graph receives their explicit binary64 flags."""

from dataclasses import dataclass
import math

from boros_run.records import require
from . import _layout
from .data import integer, number

boolean = "bool"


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


@dataclass(frozen=True, slots=True, init=False, repr=False)
class Mask:
    """A boolean array for visibility and indexing. It never requires gradients."""

    shape: tuple[int, ...]
    _bits: bytes
    dtype = boolean
    device = "cpu"
    requires_grad = False

    def __init__(self, data):
        np = _layout.numpy_array(data)
        if np is not None and data.dtype.kind == "b":
            # A bool view of arbitrary bytes can encode True as e.g. 0xff.
            dims = data.shape
            bits = data.astype(np.uint8, order="C").tobytes()
            require(len(bits) == math.prod(dims), "mask size mismatch")
            object.__setattr__(self, "shape", dims)
            object.__setattr__(self, "_bits", bits)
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
                out.append(value if type(value) is bool else bool(number("mask", value)))

        visit(data, 0)
        object.__setattr__(self, "shape", _layout.shape(shape))
        object.__setattr__(self, "_bits", bytes(out))

    @classmethod
    def _make(cls, shape, bits):
        shape = _layout.shape(shape)
        require(len(bits) == math.prod(shape), "mask size mismatch")
        obj = object.__new__(cls)
        object.__setattr__(obj, "shape", shape)
        object.__setattr__(obj, "_bits", bytes(bits))
        return obj

    @property
    def ndim(self):
        return len(self.shape)

    def numel(self):
        return len(self._bits)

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
        return self._make(dims, self._bits)

    view = reshape

    def __getitem__(self, key):
        shape, steps, start = _layout.basic(self.shape, key)
        return self._take(shape, _layout.offsets(shape, steps, start))

    def _take(self, shape, offsets):
        return self._make(shape, bytes(self._bits[i] for i in memoryview(offsets).cast("I")))

    def expand(self, *shape):
        dims = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        dims = _layout.shape(dims)
        if self.shape == dims:
            return self
        require(_layout.broadcast(self.shape, dims) == dims, "mask shape mismatch")
        if self.numel() == 1:
            return self._make(dims, self._bits*math.prod(dims))
        if self.shape == dims[-self.ndim:]:
            return self._make(dims, self._bits*(math.prod(dims)//self.numel()))
        return self._take(dims, _layout.expanded(self.shape, dims))

    def __invert__(self):
        return self._make(self.shape, self._bits.translate(bytes([1, 0]) + bytes(254)))

    def _combine(self, other, op):
        require(isinstance(other, Mask), "expected a boolean mask")
        shape = _layout.broadcast(self.shape, other.shape)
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
