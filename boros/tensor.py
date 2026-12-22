# SPDX-License-Identifier: Apache-2.0
"""Binary64 CPU tensors with checked forward and reverse evaluation."""

from array import array
from collections import namedtuple
import math
import random
import struct

from boros_run.records import require
from . import _layout as layout, _reductions
from ._graph import Node, Op, is_grad_enabled
from ._layout import axis as _axis, matrix, shape as _shape
from ._mask import Mask, boolean, is_boolean, triangular
from .data import integer, number

_RNG = random.Random(0)
float64 = "float64"


def manual_seed(seed):
    """Reset the host generator used for parameter initialization and masks."""
    require(type(seed) is int, "seed must be an integer")
    _RNG.seed(seed)


def _options(dtype, device):
    require(dtype in (None, float64, float), "only float64 tensors are supported")
    require(device in (None, "cpu"), "only the CPU device is supported")


def _args(dims):
    if len(dims) == 1 and isinstance(dims[0], (list, tuple)):
        return tuple(dims[0])
    return dims


def _read(data):
    if type(data) is float or type(data) is int:
        return (), struct.pack("<d", number("tensor element", data))
    if isinstance(data, Tensor):
        return data.shape, data._node.read()
    np = layout.numpy_array(data)
    if np is not None and data.dtype.kind in "fiu":
        dims = data.shape
        # Validate the owned snapshot, never a second read of mutable user data.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            raw = np.asarray(data, dtype="<f8", order="C").tobytes()
        values = np.frombuffer(raw, dtype="<f8")
        require(values.size == math.prod(dims), "wrong array length")
        number("tensor element", values.min())
        number("tensor element", values.max())
        return dims, raw
    if hasattr(data, "tolist"):
        data = data.tolist()
    values = array("d")
    dims = []
    leaf_depth = None

    def visit(item, depth):
        nonlocal leaf_depth
        if isinstance(item, (list, tuple, array, range)):
            require(depth < 8, "tensor rank exceeds 8")
            d = integer("dimension", len(item), 1, 4096)
            require(leaf_depth is None or depth < leaf_depth, "expected rectangular tensor data")
            if len(dims) == depth:
                dims.append(d)
                require(math.prod(dims) <= layout.MAX_CELLS, "tensor exceeds 16,777,216 elements")
            require(dims[depth] == d, "expected rectangular tensor data")
            for entry in item:
                visit(entry, depth+1)
        else:
            require(not isinstance(item, (str, bytes)), "expected numeric tensor data")
            require(len(dims) == depth, "expected rectangular tensor data")
            leaf_depth = depth
            values.append(number("tensor element", item))

    visit(data, 0)
    return _shape(dims), values.tobytes()


def _indices(index, size, *, negative=False):
    idx = as_tensor(index)
    require(isinstance(idx, Tensor) and not idx.requires_grad, "expected numeric indices without gradients")
    low = -size if negative else 0
    result = []
    for v in memoryview(idx._node.read()).cast("d"):
        if not (v.is_integer() and low <= v < size):
            raise ValueError("index out of bounds")
        result.append(int(v) % size)
    return idx.shape, result


def _result(op, shape, first, second=None, *, offsets=b""):
    shape = _shape(shape)
    recording = is_grad_enabled() and op != Op.ARGMAX
    # A no_grad subgraph may later meet the same leaf through a tracked path.
    # Cut it here so the checked tape cannot propagate through that edge.
    left = first._node
    if not recording and left.live:
        left = first.detach()._node
    if second is None:
        parents = (left,)
        tracked = left.tracked
    else:
        right = second._node
        if not recording and right.live:
            right = second.detach()._node
        parents = (left, right)
        tracked = left.tracked or right.tracked
    return Tensor._from(Node(op, shape, parents, tracked, offsets=offsets))


def _pair(x, y):
    if not isinstance(y, Tensor):
        y = as_tensor(y)
        require(isinstance(y, Tensor), "arithmetic requires a numeric tensor")
    if x.shape == y.shape:
        return x, y
    shape = layout.broadcast(x.shape, y.shape)
    return (x if x.shape == shape else x._broadcast_to(shape),
            y if y.shape == shape else y._broadcast_to(shape))


Maximum = namedtuple("Maximum", "values indices")


class Tensor:
    """A CPU value. Operations form a graph until a read or backward call."""

    __slots__ = ("_node",)
    __array_priority__ = 1000
    device = "cpu"
    dtype = float64

    def __init__(self, data, *, requires_grad=False, dtype=None, device=None):
        _options(dtype, device)
        require(type(requires_grad) is bool, "requires_grad must be boolean")
        shape, raw = _read(data)
        self._node = Node(Op.INPUT, shape, (), requires_grad, raw)

    @classmethod
    def _from(cls, node):
        obj = object.__new__(cls)
        obj._node = node
        return obj

    @classmethod
    def _leaf(cls, shape, raw, requires_grad=False):
        require(len(raw) == 8 * math.prod(shape), "wrong tensor byte length")
        require(type(requires_grad) is bool, "requires_grad must be boolean")
        return cls._from(Node(Op.INPUT, _shape(shape), (), requires_grad, raw))

    @property
    def shape(self):
        return self._node.shape

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def requires_grad(self):
        return self._node.tracked

    @property
    def is_leaf(self):
        return not self._node.parents

    @property
    def grad(self):
        return self._node.gradient

    @grad.setter
    def grad(self, value):
        if value is not None:
            require(isinstance(value, Tensor) and value.shape == self.shape,
                    "gradient must be a tensor of the same shape")
            require(value is not self and not value.requires_grad, "expected a detached gradient")
        self._node.gradient = value

    def retain_grad(self):
        require(self.requires_grad, "cannot retain gradients on a constant")
        self._node.retain = True

    def requires_grad_(self, requires_grad=True):
        require(type(requires_grad) is bool, "requires_grad must be boolean")
        if requires_grad != self.requires_grad:
            require(self.is_leaf, "requires_grad_ needs a leaf, call detach() first")
            self._replace(self._node.data, requires_grad)
        return self

    def _replace(self, raw, tracked=None):
        require(self.is_leaf and len(raw) == 8 * self.numel(), "invalid leaf update")
        old = self._node
        old.replaced = True
        self._node = Node(Op.INPUT, old.shape, (), old.tracked if tracked is None else tracked,
                          raw, old.gradient)

    def copy_(self, other):
        """Replace a leaf, invalidating outstanding backwards through its old value."""
        require(not self.requires_grad or not is_grad_enabled(), "use no_grad() to copy into a parameter")
        other = as_tensor(other)
        require(other.shape == self.shape, "copy_ needs a matching shape")
        self._replace(other._node.read())
        return self

    def detach(self):
        return Tensor._leaf(self.shape, self._node.read())

    def _identity(self):
        # A public identity operation needs its own retained gradient. A
        # detached view of a mutable leaf must keep its original value.
        if self.requires_grad and is_grad_enabled():
            return self.clone()
        return self.detach() if self.is_leaf or (self._node.live and not is_grad_enabled()) else self

    def _reshape_if_needed(self, shape):
        """Internal layout changes need no extra edge when the shape already fits."""
        return self if self.shape == shape else self.reshape(shape)

    def clone(self):
        return _result(Op.RESHAPE, self.shape, self)

    def dim(self):
        return self.ndim

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[_axis(dim, self.ndim)]

    def numel(self):
        return math.prod(self.shape)

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __len__(self):
        if not self.ndim:
            raise TypeError("a scalar has no length")
        return self.shape[0]

    def __bool__(self):
        require(self.numel() == 1, "truth value of a multi-element tensor is ambiguous")
        return bool(self.item())

    def __repr__(self):
        value = repr(self.tolist()) if self.numel() <= 24 else f"shape={self.shape}"
        return f"tensor({value}" + (", requires_grad=True)" if self.requires_grad else ")")

    def item(self):
        require(self.numel() == 1, "item() requires exactly one value")
        return struct.unpack("<d", self._node.read())[0]

    def tolist(self):
        if self.ndim == 0:
            return self.item()
        return memoryview(self._node.read()).cast("d", self.shape).tolist()

    def numpy(self):
        """Return an independent NumPy array. NumPy is optional."""
        return self.__array__()

    def __array__(self, dtype=None, copy=None):
        return layout.numpy_export(self._node.read(), self.shape, "<f8", dtype, copy)

    def backward(self, gradient=None, *, retain_graph=False):
        """Accumulate a vector-Jacobian product in all reachable tracked leaves."""
        from .autograd import backward
        backward(self, gradient, retain_graph=retain_graph)

    def reshape(self, *shape):
        shape = _args(shape)
        if -1 in shape:
            require(shape.count(-1) == 1, "only one dimension can be inferred")
            known = math.prod(_shape(tuple(d for d in shape if d != -1)))
            shape = tuple(self.numel() // known if d == -1 else d for d in shape)
        shape = _shape(shape)
        if math.prod(shape) != self.numel():
            raise ValueError(f"cannot reshape {self.shape} to {shape}")
        return self._identity() if shape == self.shape else _result(Op.RESHAPE, shape, self)

    view = reshape

    def flatten(self, start_dim=0, end_dim=-1):
        if not self.ndim:
            return self.reshape(1)
        start, end = _axis(start_dim, self.ndim), _axis(end_dim, self.ndim)
        require(start <= end, "flatten start dimension exceeds end")
        shape = self.shape
        return self.reshape(shape[:start] + (math.prod(shape[start:end+1]),) + shape[end+1:])

    def squeeze(self, dim=None):
        axis = _axis(dim, self.ndim) if dim is not None else None
        return self.reshape(tuple(n for i, n in enumerate(self.shape)
                                  if n != 1 or (axis is not None and i != axis)))

    def unsqueeze(self, dim):
        axis = _axis(dim, self.ndim+1)
        return self.reshape(self.shape[:axis] + (1,) + self.shape[axis:])

    def _route(self, shape, positions, *, reduce=False):
        shape = _shape(shape)
        count = self.numel() if reduce else math.prod(shape)
        require(len(positions) == count*4, "index map does not match tensor size")
        op = Op.SCATTER if reduce else Op.GATHER
        return _result(op, shape, self, offsets=positions)

    def _compare(self, other, op):
        if self._node.live and is_grad_enabled() and type(other) in (int, float):
            left, right = self, _constant(self.shape, other)
        else:
            left, right = _pair(self, other)
        if is_grad_enabled() and (left._node.live or right._node.live):
            # Comparisons read current values without creating reverse edges.
            if op in (float.__gt__, float.__le__):
                left, right = right, left
            code = Op.EQ if op in (float.__eq__, float.__ne__) else Op.LT
            flags = Tensor._from(Node(code, left.shape, (left._node, right._node), False))
            mask = Mask._live(flags)
            return ~mask if op in (float.__ne__, float.__ge__, float.__le__) else mask
        x = memoryview(left._node.read()).cast("d")
        y = memoryview(right._node.read()).cast("d")
        return Mask._make(left.shape, bytes(map(op, x, y)))

    def eq(self, other):
        return self._compare(other, float.__eq__)

    def ne(self, other):
        return self._compare(other, float.__ne__)

    def __lt__(self, other):
        return self._compare(other, float.__lt__)

    def __le__(self, other):
        return self._compare(other, float.__le__)

    def __gt__(self, other):
        return self._compare(other, float.__gt__)

    def __ge__(self, other):
        return self._compare(other, float.__ge__)

    lt, le, gt, ge = __lt__, __le__, __gt__, __ge__

    def where(self, condition, other):
        return where(condition, self, other)

    def masked_fill(self, mask, value):
        require(isinstance(mask, Mask), "expected a boolean mask")
        if isinstance(value, Tensor):
            require(value.ndim == 0, "expected a scalar fill value")
            return where(mask, value, self)
        value = number("fill value", value)
        if mask._flags is not None:
            return where(mask, value, self)
        shape = layout.broadcast(self.shape, mask.shape)
        x = self if self.shape == shape else self._broadcast_to(shape)
        bits = mask.expand(shape)._bits
        offsets = array("I", (layout.PADDING if v else i for i, v in enumerate(bits))).tobytes()
        # PADDING emits +0. Keep the common zero fill to one gather. Two
        # negations flip just the emitted zero when the requested fill is -0.
        if not value and math.copysign(1., value) < 0:
            return -(-x)._route(shape, offsets)
        out = x._route(shape, offsets)
        if not value:
            return out
        raw = array("d", (value if v else -0.0 for v in bits)).tobytes()
        return out + Tensor._leaf(shape, raw)

    def tril(self, diagonal=0):
        require(self.ndim >= 2 and type(diagonal) is int, "expected a matrix and integer diagonal")
        return self.masked_fill(~triangular(*self.shape[-2:], diagonal), 0.0)

    def triu(self, diagonal=0):
        require(self.ndim >= 2 and type(diagonal) is int, "expected a matrix and integer diagonal")
        return self.masked_fill(triangular(*self.shape[-2:], diagonal-1), 0.0)

    def _strided(self, shape, steps, base=0, *, reduce=False):
        dims = self.shape if reduce else shape
        stride = layout.row_window(dims, steps)
        if stride is None:
            # A common rank-3+ layer-normalization pair is one scalar
            # per physical row, repeated or reduced across the last axis.
            if base == 0 and dims and steps[-1] == 0:
                if not reduce and self.numel() == 1:
                    return _result(Op.EXPAND_SCALAR, shape, self)
                count = math.prod(shape) if reduce else self.numel()
                rows, width = matrix(dims)
                expected = layout.strides(dims[:-1]) + (0,)
                if count == rows and width == dims[-1] and all(
                    d == 1 or step == wanted
                    for d, step, wanted in zip(dims, steps, expected, strict=True)
                ):
                    op = Op.SUM_COLS if reduce else Op.BROADCAST_COLS
                    return _result(op, shape, self)
            return self._route(shape, layout.offsets(dims, steps, base), reduce=reduce)
        op = Op.SPREAD if reduce else Op.WINDOW
        return _result(op, shape, self, offsets=struct.pack("<II", base, stride))

    def __getitem__(self, key):
        if isinstance(key, Mask):
            require(key.ndim and key.shape == self.shape[:key.ndim], "mask must match leading axes")
            tail = self.shape[key.ndim:]
            size = math.prod(tail)
            # Boolean indexing has a data-dependent output shape. Snapshot
            # the selected positions once, including for a live comparison.
            bits = key._bits
            count = sum(bits)
            shape = _shape((count, *tail))
            offsets = array("I")
            for i, bit in enumerate(bits):
                if bit:
                    offsets.extend(range(i*size, (i+1)*size))
            return self._route(shape, offsets.tobytes())
        if isinstance(key, (list, Tensor, range)):
            require(self.ndim, "cannot select rows of a scalar")
            dims, indices = _indices(key, self.shape[0], negative=True)
            shape = _shape(dims + self.shape[1:])
            return self._route(shape, layout.select_map(self.shape, 0, indices))
        shape, steps, base = layout.basic(self.shape, key)
        if math.prod(shape) == self.numel() and all(s >= 0 for s in steps):
            return self.reshape(shape)
        return self._strided(shape, steps, base)

    def split(self, split_size_or_sections, dim=0):
        axis = _axis(dim, self.ndim)
        n = self.shape[axis]
        if type(split_size_or_sections) is int:
            size = integer("split size", split_size_or_sections, 1, 2**53)
            sections = [min(size, n-i) for i in range(0, n, size)]
        else:
            sections = [integer("section size", k, 1, n) for k in split_size_or_sections]
            require(sum(sections) == n, "section lengths do not match the selected dimension")
        prefix = (slice(None),)*axis
        pieces = []
        start = 0
        for size in sections:
            pieces.append(self[(*prefix, slice(start, start+size))])
            start += size
        return tuple(pieces)

    def chunk(self, chunks, dim=0):
        chunks = integer("chunks", chunks, 1, 2**53)
        width = self.shape[_axis(dim, self.ndim)]
        return self.split((width+chunks-1)//chunks, dim)

    def unbind(self, dim=0):
        return tuple(t.squeeze(dim) for t in self.split(1, dim))

    def repeat_interleave(self, repeats, dim=None):
        x = self.flatten() if dim is None else self
        axis = _axis(dim if dim is not None else 0, x.ndim)
        length = x.shape[axis]
        if type(repeats) is int:
            integer("repetitions", repeats, 1, 4096//length)
            counts = [repeats]*length
        else:
            sizes = as_tensor(repeats)
            require(isinstance(sizes, Tensor) and not sizes.requires_grad and sizes.shape == (length,),
                    "expected a detached repetition count per item")
            counts = []
            for n in sizes.tolist():
                require(n.is_integer() and 0 <= n <= 4096, "expected nonnegative integer repetitions")
                counts.append(int(n))
            integer("output axis length", sum(counts), 1, 4096)
        return x.index_select(axis, [i for i, count in enumerate(counts) for _ in range(count)])

    def contiguous(self):
        return self

    def is_contiguous(self):
        return True

    def __abs__(self):
        return self.relu() + (-self).relu()

    abs = __abs__

    def clamp(self, min=None, max=None):
        require(min is not None or max is not None, "clamp needs a minimum or maximum")
        value = self
        if self.requires_grad and is_grad_enabled():
            # Host masks would freeze the branch for every step of optimizer.run.
            if min is not None:
                value = _lower_bound(value, number("minimum", min))
            if max is not None:
                value = -_lower_bound(-value, -number("maximum", max))
            return value
        if min is not None:
            value = value.masked_fill(value < min, min)
        if max is not None:
            value = value.masked_fill(value > max, max)
        return value

    def index_select(self, dim, index):
        dim = _axis(dim, self.ndim)
        dims, indices = _indices(index, self.shape[dim])
        require(len(dims) <= 1, "index_select expects an index vector")
        shape = _shape(self.shape[:dim] + (len(indices),) + self.shape[dim+1:])
        return self._route(shape, layout.select_map(self.shape, dim, indices))

    def gather(self, dim, index):
        dim = _axis(dim, self.ndim)
        shape, indices = _indices(index, self.shape[dim])
        return self._route(shape, layout.index_map(self.shape, dim, shape, indices))

    def scatter_add(self, dim, index, src):
        dim = _axis(dim, self.ndim)
        shape, indices = _indices(index, self.shape[dim])
        src = as_tensor(src)
        require(shape == src.shape, "scatter_add needs matching source and index shapes")
        positions = layout.index_map(self.shape, dim, shape, indices)
        return self + src._route(self.shape, positions, reduce=True)

    @property
    def T(self):
        if self.ndim == 2:
            return _result(Op.TRANSPOSE, self.shape[::-1], self)
        return self.permute(tuple(reversed(range(self.ndim))))

    def t(self):
        require(self.ndim <= 2, "t() expects a scalar, vector or matrix")
        return self.T

    def permute(self, *dims):
        order = tuple(_axis(d, self.ndim) for d in _args(dims))
        require(sorted(order) == list(range(self.ndim)), "invalid permutation")
        if order == tuple(range(self.ndim)):
            return self._identity()
        if self.ndim == 2:
            return _result(Op.TRANSPOSE, self.shape[::-1], self)
        shape = tuple(self.shape[i] for i in order)
        steps = layout.strides(self.shape)
        return self._route(shape, layout.offsets(shape, [steps[i] for i in order]))

    def transpose(self, dim0, dim1):
        a = _axis(dim0, self.ndim)
        b = _axis(dim1, self.ndim)
        order = list(range(self.ndim))
        order[a], order[b] = order[b], order[a]
        return self.permute(order)

    def expand(self, *shape):
        shape = _args(shape)
        require(len(shape) >= self.ndim, f"cannot expand {self.shape} to {shape}")
        diff = len(shape) - self.ndim
        shape = _shape(tuple(self.shape[i-diff] if d == -1 and i >= diff else d
                             for i, d in enumerate(shape)))
        if self.shape == shape:
            return self._identity()
        require(layout.broadcast(self.shape, shape) == shape, f"cannot expand {self.shape} to {shape}")
        return self._broadcast_to(shape)

    def _broadcast_to(self, shape):
        """Expand to a different, already validated broadcast shape."""
        if self.numel() == math.prod(shape):
            return self.reshape(shape)
        if len(shape) > 2:
            return self._strided(shape, layout.expanded_steps(self.shape, shape))
        m, n = matrix(self.shape)
        p, q = matrix(shape)
        x = self if self.shape == (m, n) else self.reshape(m, n)
        if m != p:
            x = _result(Op.BROADCAST_ROWS, (p, n), x)
        if n != q:
            x = _result(Op.BROADCAST_ROWS, (q, p), x.T).T
        return x if x.shape == shape else x.reshape(shape)

    def _binary(self, op, other):
        x, y = _pair(self, other)
        return _result(op, x.shape, x, y)

    def __add__(self, other):
        return self._binary(Op.ADD, other)

    __radd__ = __add__
    add = __add__

    def __sub__(self, other):
        return self._binary(Op.SUB, other)

    sub = __sub__

    def __rsub__(self, other):
        return as_tensor(other) - self

    def __mul__(self, other):
        return self._binary(Op.MUL, other)

    __rmul__ = __mul__
    mul = __mul__

    def __truediv__(self, other):
        return self._binary(Op.DIV, other)

    div = __truediv__

    def __rtruediv__(self, other):
        return as_tensor(other) / self

    def __neg__(self):
        return _result(Op.NEG, self.shape, self)

    def square(self):
        return self * self

    def __pow__(self, exponent):
        if exponent == 0.5:
            return self.sqrt()
        require(type(exponent) is int and -64 <= exponent <= 64, "expected an integer power or 0.5")
        if exponent < 0:
            return 1 / (self ** -exponent)
        if exponent == 0:
            return self * 0.0 + 1.0
        if exponent == 1:
            return self._identity()
        half = exponent // 2
        y = (self if half == 1 else self ** half).square()
        return y * self if exponent % 2 else y

    pow = __pow__

    def __matmul__(self, other):
        other = as_tensor(other)
        if not self.ndim or not other.ndim or self.shape[-1] != other.shape[-2 if other.ndim > 1 else 0]:
            raise ValueError(f"incompatible matmul shapes {self.shape} and {other.shape}")
        if self.ndim == other.ndim == 2:
            return _result(Op.MATMUL, (self.shape[0], other.shape[1]), self, other)
        a = self.unsqueeze(0) if self.ndim == 1 else self
        b = other.unsqueeze(1) if other.ndim == 1 else other
        batch = layout.broadcast(a.shape[:-2], b.shape[:-2])
        m, k, n = a.shape[-2], a.shape[-1], b.shape[-1]
        shape = batch + (() if self.ndim == 1 else (m,)) + (() if other.ndim == 1 else (n,))
        _shape(shape)
        # A shared projection needs one GEMM per row block, without expanding
        # a copy of the weights for every item in the batch.
        if b.ndim == 2:
            rows = a.numel() // k
            if rows <= 4096:
                tile = a._reshape_if_needed((rows, k))
                return _result(Op.MATMUL, (rows, n), tile, b)._reshape_if_needed(shape)
            pieces = []
            for start in range(0, rows, 4096):
                size = min(4096, rows-start)
                tile = _matrix_block(a, start, size, k)
                pieces.append(_result(Op.MATMUL, (size, n), tile, b))
            return _join(pieces, shape)

        # Batch planes are stacked along the physical row axis. For each
        # block the checked program infers the plane count from B.rows/K.
        left = a if a.shape[:-2] == batch else a.expand(batch + (m, k))
        right = b if b.shape[:-2] == batch else b.expand(batch + (k, n))
        planes = math.prod(batch)
        limit = 4096 // max(m, k)
        require(planes <= limit * 1024, "batched product exceeds graph node limit")
        if planes <= limit:
            z = _result(Op.BATCH_MATMUL, batch + (m, n), left, right)
            return z._reshape_if_needed(shape)
        pieces = []
        for start in range(0, planes, limit):
            size = min(limit, planes-start)
            x = _matrix_block(left, start*m, size*m, k)
            y = _matrix_block(right, start*k, size*k, n)
            pieces.append(_result(Op.BATCH_MATMUL, (size*m, n), x, y))
        return _join(pieces, shape)

    matmul = __matmul__

    def __rmatmul__(self, other):
        return as_tensor(other) @ self

    def sum(self, dim=None, keepdim=False):
        reduced = layout.axes(dim, self.ndim)
        shape = tuple(1 if i in reduced else n for i, n in enumerate(self.shape)
                      if keepdim or i not in reduced)
        if len(reduced) == self.ndim:
            return _result(Op.SUM, shape, self)
        if self.ndim > 2:
            keep = tuple(1 if i in reduced else n for i, n in enumerate(self.shape))
            return self._strided(shape, layout.expanded_steps(keep, self.shape), reduce=True)
        axis = reduced[0]
        x = self if axis == 0 else self.T
        out = _result(Op.SUM_ROWS, (1, x.shape[1]), x)
        if keepdim:
            return out if axis == 0 else out.T
        return out.reshape(-1)

    def mean(self, dim=None, keepdim=False):
        axes = layout.axes(dim, self.ndim)
        count = math.prod(self.shape[i] for i in axes)
        return self.sum(dim, keepdim) / count

    def var(self, dim=None, keepdim=False, *, correction=1):
        axes = layout.axes(dim, self.ndim)
        count = math.prod(self.shape[i] for i in axes)
        integer("variance correction", correction, 0, count-1)
        return (self - self.mean(dim, True)).square().sum(dim, keepdim) / (count - correction)

    min = _reductions.min
    argmin = _reductions.argmin
    amin = _reductions.amin
    amax = _reductions.amax
    std = _reductions.std
    std_mean = _reductions.std_mean
    var_mean = _reductions.var_mean
    logsumexp = _reductions.logsumexp

    def relu(self):
        return _result(Op.RELU, self.shape, self)

    def exp(self):
        return _result(Op.EXP, self.shape, self)

    def log(self):
        return _result(Op.LOG, self.shape, self)

    def sqrt(self):
        return _result(Op.SQRT, self.shape, self)

    def tanh(self):
        return _result(Op.TANH, self.shape, self)

    def sigmoid(self):
        return _result(Op.SIGMOID, self.shape, self)

    def _rows(self, op, dim, keepdim=False, *, emit=_result):
        axis = _axis(dim, max(1, self.ndim))
        reduce = op in (Op.MAX, Op.ARGMAX)
        if self.ndim == 0:
            return emit(op, (), self)
        order = tuple(i for i in range(self.ndim) if i != axis) + (axis,)
        moved = self if axis == self.ndim-1 else self.permute(order)
        width = moved.shape[-1]
        rows = moved.numel() // width
        out_width = 1 if reduce else width
        if rows <= 4096:
            out = emit(op, (rows, out_width), moved._reshape_if_needed((rows, width)))
        else:
            pieces = []
            for i in range(0, rows, 4096):
                m = min(rows-i, 4096)
                mapping = array("I", range(i*width, (i+m)*width)).tobytes()
                tile = moved._route((m, width), mapping)
                pieces.append(emit(op, (m, out_width), tile))
            out = _join(pieces, moved.shape[:-1] + (out_width,))
        if reduce:
            result = out._reshape_if_needed(moved.shape[:-1])
            return result.unsqueeze(axis) if keepdim else result
        result = out._reshape_if_needed(moved.shape)
        if axis == self.ndim-1:
            return result
        return result.permute(tuple(order.index(i) for i in range(self.ndim)))

    def softmax(self, dim=-1):
        return self._rows(Op.SOFTMAX, dim)

    def log_softmax(self, dim=-1):
        return self._rows(Op.LOG_SOFTMAX, dim)

    def argmax(self, dim=None, keepdim=False):
        """Detached binary64 indices. The earliest position wins a tie."""
        if dim is not None:
            return self._rows(Op.ARGMAX, dim, keepdim)
        raw = self._reshape_if_needed(matrix(self.shape))
        row = int(raw._rows(Op.MAX, 1)._rows(Op.ARGMAX, 0).item())
        col = raw[row]._rows(Op.ARGMAX, 0)
        return (col + row*raw.shape[1]).reshape((1,)*self.ndim if keepdim else ())

    def max(self, dim=None, keepdim=False):
        """First-maximum pullback. A dimensional reduction also returns indices."""
        if dim is not None:
            return Maximum(self._rows(Op.MAX, dim, keepdim), self.argmax(dim, keepdim))
        best = self._reshape_if_needed(matrix(self.shape))._rows(Op.MAX, 1)._rows(Op.MAX, 0)
        return best._reshape_if_needed((1,)*self.ndim if keepdim else ())


def _constant(shape, value):
    """Broadcast one physical row without a full-size host offset table."""
    rows, cols = matrix(shape)
    if rows == 1:
        return full(shape, value)
    return _result(Op.BROADCAST_ROWS, shape, full((1, cols), value))


def where(condition, input, other):
    """Select numeric values with three-way broadcasting and gradients to both branches."""
    require(isinstance(condition, Mask), "expected a boolean mask")
    x, y = as_tensor(input), as_tensor(other)
    require(isinstance(x, Tensor) and isinstance(y, Tensor), "expected two numeric branches")
    shape = layout.broadcast(condition.shape, x.shape, y.shape)

    def expand(t):
        return t if t.shape == shape else t._broadcast_to(shape)

    if condition._flags is None:
        if type(input) in (int, float):
            return y.masked_fill(condition, input)
        if type(other) in (int, float):
            return x.masked_fill(~condition, other)
        # Static choices need one u32 offset per result instead of binary64
        # flag fields. Joining first keeps a gradient path to both branches.
        bits = condition.expand(shape)._bits
        n = len(bits)
        pair = _result(Op.JOIN, matrix((2*n, 1)), expand(x), expand(y))
        offsets = array("I", (i if bit else i+n for i, bit in enumerate(bits)))
        return pair._route(shape, offsets.tobytes())

    def gate(t, invert, negate=False):
        flags = expand(condition._tensor(invert=invert))
        value = expand(-t if negate else t)
        selected = _result(Op.GATE, shape, value, flags)
        return -selected if negate else selected

    # An inactive gate emits -0. A literal zero branch needs just one gate.
    # Negating twice switches the fill to +0 without changing selected signs.
    if type(input) in (int, float) and not input:
        return gate(y, True, math.copysign(1., input) > 0)
    if type(other) in (int, float) and not other:
        return gate(x, False, math.copysign(1., other) > 0)
    if type(input) in (int, float):
        x = _constant(shape, input)
    if type(other) in (int, float):
        y = _constant(shape, other)
    return gate(x, False) + gate(y, True)


def _lower_bound(value, bound):
    """Select max(x, bound) on the tape. Ties keep x and its derivative."""
    parts = []
    for start in range(0, value.numel(), 4096):
        count = min(4096, value.numel()-start)
        tile = _matrix_block(value, start, count, 1)
        pair = _result(Op.JOIN, (2, count), tile, full(count, bound))
        parts.append(_result(Op.MAX, (count, 1), pair.T))
    return _join(parts, value.shape)


def _matrix_block(t, start, rows, cols):
    if not start and rows*cols == t.numel():
        return t._reshape_if_needed((rows, cols))
    mapping = array("I", range(start*cols, (start+rows)*cols)).tobytes()
    return t._route((rows, cols), mapping)


def _join(parts, shape):
    """Balanced binary concatenation of flat storage, then the logical view."""
    shape = _shape(shape)
    require(parts and sum(t.numel() for t in parts) == math.prod(shape), "incompatible output shape")
    while len(parts) > 1:
        merged = []
        for i in range(0, len(parts)-1, 2):
            x, y = parts[i:i+2]
            dims = shape if len(parts) == 2 else matrix((x.numel()+y.numel(), 1))
            merged.append(_result(Op.JOIN, dims, x, y))
        if len(parts) % 2:
            merged.append(parts[-1])
        parts = merged
    return parts[0]._reshape_if_needed(shape)


def cat(tensors, dim=0):
    values = tuple(tensors)
    require(values and all(isinstance(x, Tensor) for x in values), "expected nonempty tensor list")
    rank = values[0].ndim
    axis = _axis(dim, rank)
    order = (axis,) + tuple(i for i in range(rank) if i != axis)
    parts = [x.permute(order) for x in values] if axis else values
    tail = parts[0].shape[1:]
    require(all(x.ndim == rank and x.shape[1:] == tail for x in parts), "incompatible concatenation shapes")
    joined = _join(parts, (sum(x.shape[0] for x in parts),) + tail)
    if not axis:
        return joined if len(values) > 1 else joined._identity()
    return joined.permute(tuple(order.index(i) for i in range(rank)))


def stack(tensors, dim=0):
    return cat((x.unsqueeze(dim) for x in tensors), dim)


def bmm(x, y):
    require(x.ndim == y.ndim == 3 and x.shape[0] == y.shape[0], "expected matching matrix batches")
    return x @ y


def tensor(data, *, requires_grad=False, dtype=None, device=None):
    if dtype in (boolean, bool) or (dtype is None and is_boolean(data)):
        _options(None, device)
        require(requires_grad is False, "boolean masks cannot require gradients")
        return data if isinstance(data, Mask) else Mask(data, inferred=dtype is None)
    return Tensor(data, requires_grad=requires_grad, dtype=dtype, device=device)


def as_tensor(data, *, dtype=None, device=None):
    if dtype in (boolean, bool) or (dtype is None and is_boolean(data)):
        return tensor(data, dtype=dtype, device=device)
    _options(dtype, device)
    return data if isinstance(data, Tensor) else Tensor(data)


def from_numpy(array):
    """Copy a NumPy array into a binary64 leaf or a boolean mask."""
    return tensor(array)


def full(size, fill_value, *, requires_grad=False, dtype=None, device=None):
    shape = _shape((size,) if type(size) is int else size)
    if dtype in (boolean, bool) or (type(fill_value) is bool and dtype is None):
        _options(None, device)
        require(requires_grad is False, "boolean masks cannot require gradients")
        value = fill_value if type(fill_value) is bool else bool(number("mask", fill_value))
        return Mask._make(shape, bytes([value])*math.prod(shape))
    _options(dtype, device)
    raw = struct.pack("<d", number("fill value", fill_value)) * math.prod(shape)
    return Tensor._leaf(shape, raw, requires_grad)


def zeros(*size, **kwargs):
    return full(_args(size), 0, **kwargs)


def ones(*size, **kwargs):
    return full(_args(size), 1, **kwargs)


def zeros_like(x, **kwargs):
    return zeros(x.shape, **kwargs)


def ones_like(x, **kwargs):
    return ones(x.shape, **kwargs)


def _random(size, draw, *, requires_grad=False, dtype=None, device=None):
    _options(dtype, device)
    shape = _shape(_args(size))
    raw = array("d", (draw() for _ in range(math.prod(shape)))).tobytes()
    return Tensor._leaf(shape, raw, requires_grad)


def rand(*size, **kwargs):
    return _random(size, _RNG.random, **kwargs)


def randn(*size, **kwargs):
    return _random(size, _RNG.gauss, **kwargs)


def arange(start, end=None, step=1, *, requires_grad=False, dtype=None, device=None):
    if end is None:
        start, end = 0, start
    start = number("start", start)
    end = number("end", end)
    step = number("step", step)
    require(step, "step cannot be zero")
    count = (end-start)/step
    require(0 < count <= 4096, "arange must contain 1 to 4,096 entries")
    return tensor([start + step*i for i in range(math.ceil(count))],
                  requires_grad=requires_grad, dtype=dtype, device=device)


def matmul(a, b):
    return as_tensor(a) @ b
