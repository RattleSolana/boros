# SPDX-License-Identifier: Apache-2.0
"""Binary64 CPU tensors with checked forward and reverse evaluation."""

from array import array
import math
import random
import struct

from boros_run.records import require
from ._graph import Node, Op, is_grad_enabled, matrix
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


def _shape(dimensions):
    dims = tuple(dimensions)
    require(len(dims) <= 2, "expected a scalar, vector or matrix")
    for n in dims:
        integer("dimension", n, 1, 4096)
    return dims


def _args(dims):
    if len(dims) == 1 and isinstance(dims[0], (list, tuple)):
        return tuple(dims[0])
    return dims


def _axis(dim, rank):
    require(type(dim) is int and -rank <= dim < rank, f"invalid dimension {dim} for rank {rank}")
    return dim % rank


def _read(data):
    if isinstance(data, Tensor):
        return data.shape, data._node.read()
    if hasattr(data, "tolist"):
        data = data.tolist()
    if isinstance(data, (list, tuple, array, range)):
        require(0 < len(data) <= 4096, "expected 1 to 4,096 elements on the first axis")
        if isinstance(data[0], (list, tuple, array, range)):
            shape = _shape((len(data), len(data[0])))
            values = array("d")
            for row in data:
                require(isinstance(row, (list, tuple, array, range)) and len(row) == shape[1],
                        "expected rectangular tensor data")
                values.extend(number("tensor element", x) for x in row)
        else:
            shape = (len(data),)
            values = array("d", (number("tensor element", x) for x in data))
    else:
        require(not isinstance(data, (str, bytes)), "expected numeric tensor data")
        shape = ()
        values = array("d", [number("tensor element", data)])
    return shape, values.tobytes()


def _result(op, shape, *inputs):
    shape = _shape(shape)
    tracked = is_grad_enabled() and any(x.requires_grad for x in inputs)
    # A no_grad subgraph may later meet the same leaf through a tracked path.
    # Cut it here so the checked tape cannot propagate through that edge.
    parents = tuple(x._node if tracked or not x.requires_grad else x.detach()._node
                    for x in inputs)
    return Tensor._from(Node(op, shape, parents, tracked))


def _pair(x, y):
    other = as_tensor(y)
    m, n = matrix(x.shape)
    p, q = matrix(other.shape)
    require((m == p or min(m, p) == 1) and (n == q or min(n, q) == 1),
            f"cannot broadcast {x.shape} with {other.shape}")
    rank = max(x.ndim, other.ndim)
    shape = (max(m, p), max(n, q))[2-rank:]
    return x.expand(shape), other.expand(shape)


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

    def clone(self):
        return _result(Op.RESHAPE, self.shape, self)

    def dim(self):
        return self.ndim

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[_axis(dim, self.ndim)]

    def numel(self):
        return math.prod(self.shape)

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
        raw = self._node.read()
        if self.ndim == 1:
            return list(memoryview(raw).cast("d"))
        return [list(row) for row in struct.iter_unpack(f"<{self.shape[1]}d", raw)]

    def numpy(self):
        """Return an independent NumPy array. NumPy is optional."""
        import numpy as np
        return np.frombuffer(self._node.read(), dtype="<f8").reshape(self.shape).copy()

    def __array__(self, dtype=None, copy=None):
        import numpy as np
        values = np.frombuffer(self._node.read(), dtype="<f8").reshape(self.shape)
        if copy is False:
            require(dtype is None or dtype == values.dtype, "a dtype conversion requires a copy")
            return values
        return values.astype(values.dtype if dtype is None else dtype, copy=True)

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
        require(math.prod(shape) == self.numel(), f"cannot reshape {self.shape} to {shape}")
        return self if shape == self.shape else _result(Op.RESHAPE, shape, self)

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

    @property
    def T(self):
        if self.ndim < 2:
            return self
        return _result(Op.TRANSPOSE, self.shape[::-1], self)

    def t(self):
        return self.T

    def transpose(self, dim0, dim1):
        a = _axis(dim0, self.ndim)
        b = _axis(dim1, self.ndim)
        return self if a == b else self.T

    def expand(self, *shape):
        shape = _args(shape)
        require(len(shape) >= self.ndim, f"cannot expand {self.shape} to {shape}")
        diff = len(shape) - self.ndim
        shape = _shape(tuple(self.shape[i-diff] if d == -1 and i >= diff else d
                             for i, d in enumerate(shape)))
        if self.shape == shape:
            return self
        m, n = matrix(self.shape)
        p, q = matrix(shape)
        require(m in (1, p) and n in (1, q), f"cannot expand {self.shape} to {shape}")
        x = self.reshape(m, n)
        if m != p:
            x = _result(Op.BROADCAST_ROWS, (p, n), x)
        if n != q:
            x = _result(Op.BROADCAST_ROWS, (q, p), x.T).T
        return x.reshape(shape)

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
            return self
        y = (self ** (exponent // 2)).square()
        return y * self if exponent % 2 else y

    pow = __pow__

    def __matmul__(self, other):
        other = as_tensor(other)
        require(self.ndim and other.ndim and self.shape[-1] == other.shape[0],
                f"incompatible matmul shapes {self.shape} and {other.shape}")
        a = self.unsqueeze(0) if self.ndim == 1 else self
        b = other.unsqueeze(1) if other.ndim == 1 else other
        result = _result(Op.MATMUL, (a.shape[0], b.shape[1]), a, b)
        return result.reshape(self.shape[:-1] + other.shape[1:])

    matmul = __matmul__

    def __rmatmul__(self, other):
        return as_tensor(other) @ self

    def sum(self, dim=None, keepdim=False):
        if dim is None or self.ndim <= 1:
            if dim is not None:
                _axis(dim, max(1, self.ndim))
            return _result(Op.SUM, (1,) * self.ndim if keepdim else (), self)
        axis = _axis(dim, self.ndim)
        x = self if axis == 0 else self.T
        out = _result(Op.SUM_ROWS, (1, x.shape[1]), x)
        if keepdim:
            return out if axis == 0 else out.T
        return out.reshape(-1)

    def mean(self, dim=None, keepdim=False):
        count = self.numel() if dim is None or not self.ndim else self.size(dim)
        return self.sum(dim, keepdim) / count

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

    def _softmax(self, op, dim):
        axis = _axis(dim, max(1, self.ndim))
        if axis == 0 and self.ndim == 2:
            return _result(op, self.shape[::-1], self.T).T
        return _result(op, self.shape, self)

    def softmax(self, dim=-1):
        return self._softmax(Op.SOFTMAX, dim)

    def log_softmax(self, dim=-1):
        return self._softmax(Op.LOG_SOFTMAX, dim)

    def argmax(self, dim=None, keepdim=False):
        """Host-side first maximum, returned as a detached tensor of indices."""
        def best(row):
            return max(range(len(row)), key=row.__getitem__)

        if dim is None or self.ndim < 2:
            if dim is not None:
                _axis(dim, max(1, self.ndim))
            result = tensor(best(memoryview(self._node.read()).cast("d")))
            return result.reshape((1,)*self.ndim) if keepdim else result
        axis = _axis(dim, 2)
        rows = self.tolist()
        out = tensor([best(row) for row in (zip(*rows, strict=True) if not axis else rows)])
        return out.unsqueeze(axis) if keepdim else out


def tensor(data, *, requires_grad=False, dtype=None, device=None):
    return Tensor(data, requires_grad=requires_grad, dtype=dtype, device=device)


def as_tensor(data, *, dtype=None, device=None):
    _options(dtype, device)
    return data if isinstance(data, Tensor) else Tensor(data)


def from_numpy(array):
    """Copy a NumPy array into a binary64 leaf."""
    return tensor(array)


def full(size, fill_value, *, requires_grad=False, dtype=None, device=None):
    _options(dtype, device)
    shape = _shape((size,) if type(size) is int else size)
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


def matmul(a, b):
    return as_tensor(a) @ b
