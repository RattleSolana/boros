# SPDX-License-Identifier: Apache-2.0
"""Plan row-major index maps. Rattle reads the u32 offsets and moves the data."""

from array import array
from functools import lru_cache
from itertools import product
import math
import sys

from boros_run.records import require

MAX_CELLS = 1 << 24
PADDING = 0xffffffff


def shape(dims):
    dims = tuple(dims)
    require(len(dims) <= 8, "tensor rank exceeds 8")
    for d in dims:
        if type(d) is not int or not 1 <= d <= 4096:
            raise ValueError("dimension must be in 1..4096")
    matrix(dims)
    return dims


@lru_cache(maxsize=512)
def matrix(dims):
    """Choose a legal physical shape while preserving the contiguous sequence."""
    if not dims:
        return 1, 1
    total = math.prod(dims)
    require(total <= MAX_CELLS, "tensor exceeds 16,777,216 elements")
    cols = dims[-1]
    if total // cols <= 4096:
        return total // cols, cols
    for d in reversed(dims[:-1]):
        cols *= d
        if cols > 4096:
            break
        if total // cols <= 4096:
            return total // cols, cols
    for n in range(4096, 0, -1):
        if total % n == 0 and total // n <= 4096:
            return total // n, n
    raise ValueError("cannot pack this number of elements into a 4,096 by 4,096 matrix")


def numpy_array(data):
    """Recognize plain arrays without importing NumPy or bypassing subclass semantics."""
    np = sys.modules.get("numpy")
    if type(data) is getattr(np, "ndarray", None):
        shape(data.shape)  # Check even a huge broadcast view before copying it.
        return np
    return None


def numpy_export(raw, shape, storage, dtype, copy):
    import numpy as np
    values = np.frombuffer(raw, dtype=storage).reshape(shape)
    if copy is False:
        require(dtype is None or dtype == values.dtype, "a dtype conversion requires a copy")
        return values
    return values.astype(values.dtype if dtype is None else dtype, copy=True)


@lru_cache(maxsize=512)
def strides(dims):
    return tuple(math.prod(dims[i+1:]) for i in range(len(dims)))


def axis(dim, rank):
    if type(dim) is not int or not -rank <= dim < rank:
        raise ValueError(f"invalid dimension {dim} for rank {rank}")
    return dim % rank


def axes(dim, rank):
    if dim is None:
        return tuple(range(rank))
    if type(dim) is int:
        selected = axis(dim, max(rank, 1))
        return (selected,) if rank else ()
    given = tuple(dim)
    result = tuple(axis(d, max(rank, 1)) for d in given)
    require(len(set(result)) == len(result), "repeated reduction axis")
    return result if result and rank else tuple(range(rank))


@lru_cache(maxsize=512)
def broadcast(*shapes):
    rank = max(map(len, shapes))
    result = [1] * rank
    for dims in shapes:
        for i, n in enumerate(reversed(dims), 1):
            old = result[-i]
            require(n == old or min(n, old) == 1, f"cannot broadcast {shapes}")
            result[-i] = max(n, old)
    return shape(result)


def _offsets(dims, steps, start):
    # Each axis has a constant stride. Build one row at a time instead of
    # allocating a Python tuple for every element of a large matrix.
    if not dims:
        return array("I", [start]).tobytes()
    outer = (range(0, d*s, s) if s else (0,)*d for d, s in zip(dims[:-1], steps[:-1], strict=True))
    width, step = dims[-1], steps[-1]
    out = array("I")
    for prefix in product(*outer):
        base = start + sum(prefix)
        if step:
            out.extend(range(base, base + width*step, step))
        else:
            out.extend(array("I", [base]) * width)
    return out.tobytes()


_cached_offsets = lru_cache(maxsize=48)(_offsets)


def offsets(dims, steps, start=0):
    """Cache at most 48 MiB of frequently used affine layouts."""
    fn = _cached_offsets if math.prod(dims) <= 262144 else _offsets
    return fn(tuple(dims), tuple(steps), start)


def row_window(dims, steps):
    """Return the physical row stride only when every row is contiguous."""
    rows, cols = matrix(dims)
    if rows * cols <= 2:
        return None
    if cols != dims[-1]:
        return cols if all(d == 1 or s == r
                           for d, s, r in zip(dims, steps, strides(dims), strict=True)) else None
    if cols > 1 and steps[-1] != 1:
        return None
    width = 1
    stride = None
    for dim, step in zip(reversed(dims[:-1]), reversed(steps[:-1]), strict=True):
        if dim == 1:
            continue
        if stride is None:
            if not 0 <= step <= MAX_CELLS:
                return None
            stride = step
        if step != width * stride:
            return None
        width *= dim
    return cols if stride is None else stride


@lru_cache(maxsize=512)
def expanded_steps(src, out):
    src = (1,) * (len(out)-len(src)) + src
    return tuple(s if d != 1 else 0 for d, s in zip(src, strides(src), strict=True))


def expanded(src, out):
    return offsets(out, expanded_steps(src, out))


def basic(dims, key):
    """Integer, slice, ellipsis and new-axis indexing as an affine map."""
    keys = key if isinstance(key, tuple) else (key,)
    consumed = sum(k is not None and k is not Ellipsis for k in keys)
    require(consumed <= len(dims) and sum(k is Ellipsis for k in keys) <= 1,
            "too many indices or ellipses")
    tail = (slice(None),) * (len(dims)-consumed)
    if any(k is Ellipsis for k in keys):
        full = []
        for k in keys:
            full.extend(tail if k is Ellipsis else (k,))
        keys = full
    else:
        keys += tail
    source = iter(zip(dims, strides(dims), strict=True))
    start = 0
    out, steps = [], []
    for key in keys:
        if key is None:
            out.append(1)
            steps.append(0)
            continue
        d, stride = next(source)
        if isinstance(key, slice):
            idx = range(*key.indices(d))
            require(len(idx), "empty slices are unsupported")
            start += idx.start * stride
            out.append(len(idx))
            steps.append(idx.step * stride)
        else:
            require(type(key) is int and -d <= key < d, "invalid index")
            start += (key % d) * stride
    return shape(out), steps, start


def index_map(src, dim, index_shape, indices):
    """Offset of each index element in a same-rank gather or scatter."""
    require(len(src) == len(index_shape) and all(
        k == dim or t <= d for k, (d, t) in enumerate(zip(src, index_shape, strict=True))),
        "index shape must fit every unselected axis")
    steps = list(strides(src))
    step = steps[dim]
    steps[dim] = 0
    origins = memoryview(offsets(index_shape, steps)).cast("I")
    return array("I", (base + step*i for base, i in zip(origins, indices, strict=True))).tobytes()


@lru_cache(maxsize=16)
def _row_offsets(rows, width):
    # At most 4 MiB of u32 offsets in total. Never retain an index tensor.
    return tuple(array("I", range(start, start+width)).tobytes()
                 for start in range(0, rows*width, width))


def select_map(src, dim, indices):
    width = math.prod(src[dim+1:])
    if dim == 0 and width == 1:
        return array("I", indices).tobytes()
    # Reuse contiguous row offsets for small embedding tables. Keep the
    # table no larger than the requested map and bound the join's work list.
    if dim == 0 and src[0] <= len(indices) <= 4096 and src[0]*width <= 65536:
        table = _row_offsets(src[0], width)
        return b"".join(map(table.__getitem__, indices))
    outer = math.prod(src[:dim])
    data = array("I")
    for i in range(outer):
        for j in indices:
            start = (i*src[dim]+j)*width
            data.extend(range(start, start+width))
    return data.tobytes()
