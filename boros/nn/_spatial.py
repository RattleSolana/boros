# SPDX-License-Identifier: Apache-2.0
"""Signal and image operators using indexed gather, checked GEMM and reductions."""

from array import array
from functools import lru_cache
import math

from boros_run.records import require
from .. import _layout
from .._graph import Op
from ..data import integer
from ..tensor import Tensor, _join, as_tensor, cat


def pair(value, name, *, low=1):
    dims = (value, value) if type(value) is int else value
    require(type(dims) in (list, tuple) and len(dims) == 2, f"expected one or two {name} values")
    return tuple(integer(name, d, low, 4096) for d in dims)


def _extent(n, k, stride, padding, dilation, ceil):
    size = (n + 2*padding - dilation*(k-1) - 1 + (stride-1 if ceil else 0)) // stride + 1
    if ceil and (size-1)*stride >= n + padding:
        size -= 1
    return integer("output size", size, 1, 4096)


def _geometry(shape, kernel, stride, padding, dilation, ceil=False):
    kernel = pair(kernel, "kernel size")
    stride = pair(stride, "stride")
    padding = pair(padding, "padding", low=0)
    dilation = pair(dilation, "dilation")
    size = tuple(_extent(n, k, s, p, d, ceil) for n, k, s, p, d in
                 zip(shape[-2:], kernel, stride, padding, dilation, strict=True))
    return size, kernel, stride, padding, dilation


def _image(x):
    require(x.ndim in (3, 4), "expected channels, height, width and an optional batch axis")
    return x.unsqueeze(0) if x.ndim == 3 else x


def _positions(shape, geometry, channels, start, count, maximum):
    """Flat source offset for each (output position, input channel, kernel cell)."""
    _, c, height, width = shape
    (oh, ow), (kh, kw), (sh, sw), (ph, pw), (dh, dw) = geometry
    first, last = channels
    mapping = array("I")
    missing = _layout.PADDING
    for row in range(start, start+count):
        batch, loc = divmod(row, oh*ow)
        i, j = divmod(loc, ow)
        top, left = i*sh - ph, j*sw - pw
        base = len(mapping)
        for channel in range(first, last):
            plane = (batch*c + channel)*height
            for r in range(top, top+kh*dh, dh):
                if not 0 <= r < height:
                    mapping.extend([missing]*kw)
                elif left >= 0 and left + (kw-1)*dw < width:
                    offset = (plane+r)*width + left
                    mapping.extend(range(offset, offset + kw*dw, dw))
                else:
                    offset = (plane+r)*width
                    for col in range(left, left + kw*dw, dw):
                        mapping.append(offset + col if 0 <= col < width else missing)
        if maximum and (ph or pw or top+(kh-1)*dh >= height or left+(kw-1)*dw >= width):
            # Repeat the first valid value instead of inserting an infinity.
            # Its offset is the same even if this extra copy wins a tie.
            valid = next((p for p in mapping[base:] if p != missing), None)
            require(valid is not None, "empty max-pooling window")
            for t in range(base, len(mapping)):
                if mapping[t] == missing:
                    mapping[t] = valid
    return mapping.tobytes()


_cached_positions = lru_cache(maxsize=48)(_positions)


def _map(shape, geometry, channels, start, count, maximum=False):
    length = (channels[1]-channels[0])*math.prod(geometry[1])*count
    require(length <= _layout.MAX_CELLS, "patch layout exceeds 16,777,216 elements")
    fn = _cached_positions if length <= 262144 else _positions
    return fn(tuple(shape), geometry, channels, start, count, maximum)


def unfold(input, kernel_size, dilation=1, padding=0, stride=1):
    """Return (N, C * kernel_height * kernel_width, output_positions)."""
    require(input.ndim == 4, "unfold expects NCHW input")
    n, c, _, _ = input.shape
    geometry = _geometry(input.shape, kernel_size, stride, padding, dilation)
    positions = math.prod(geometry[0])
    extent = c*math.prod(geometry[1])
    shape = _layout.shape((n, positions, extent))
    mapping = _map(input.shape, geometry, (0, c), 0, n*positions)
    return input._route(shape, mapping).transpose(1, 2)


def fold(input, output_size, kernel_size, dilation=1, padding=0, stride=1):
    """Add overlapping NCHW patches in their original row order."""
    require(input.ndim == 3, "fold expects (N, C * kernel size, positions)")
    n, extent, positions = input.shape
    hw = pair(output_size, "output size")
    geometry = _geometry(hw, kernel_size, stride, padding, dilation)
    c, rest = divmod(extent, math.prod(geometry[1]))
    require(not rest and positions == math.prod(geometry[0]), "incompatible patch or output size")
    shape = _layout.shape((n, c, *hw))
    mapping = _map(shape, geometry, (0, c), 0, n*positions)
    return input.transpose(1, 2)._route(shape, mapping, reduce=True)


def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """Cross-correlate NCHW or CHW input with OIHW weights."""
    input = as_tensor(input)
    x = _image(input)
    n, c, _, _ = x.shape
    require(weight.ndim == 4, "conv2d weight must have four dimensions")
    outputs, depth, kh, kw = weight.shape
    groups = integer("groups", groups, 1, c)
    require(depth*groups == c and outputs % groups == 0, "incompatible convolution groups")
    if bias is not None:
        require(bias.shape == (outputs,), "expected a bias per output channel")
    if padding == "same":
        stride = pair(stride, "stride")
        require(stride == (1, 1), "same padding requires stride one")
        dilation = pair(dilation, "dilation")
        left = ((kh-1)*dilation[0]//2, (kw-1)*dilation[1]//2)
        geometry = (x.shape[-2:], (kh, kw), stride, left, dilation)
    else:
        padding = 0 if padding == "valid" else padding
        geometry = _geometry(x.shape, (kh, kw), stride, padding, dilation)
    oh, ow = geometry[0]
    _layout.shape((n, outputs, oh, ow))
    width = integer("elements in a filter", depth*kh*kw, 1, 4096)
    chunk = outputs // groups
    kernels = weight.reshape(outputs, width)
    rows = n*oh*ow
    require(width*rows*groups <= _layout.MAX_CELLS, "convolution patches exceed graph limit")
    groups_out = []
    for group in range(groups):
        src = (group*depth, (group+1)*depth)
        selected = slice(group*chunk, (group+1)*chunk)
        w = (kernels if groups == 1 else kernels[selected]).T
        b = bias if groups == 1 or bias is None else bias[selected]
        pieces = []
        for i in range(0, rows, 4096):
            count = min(4096, rows-i)
            mapping = _map(x.shape, geometry, src, i, count)
            patch = x._route((count, width), mapping)
            scores = patch @ w
            pieces.append(scores if b is None else scores + b)
        groups_out.append(_join(pieces, (n, oh, ow, chunk)))
    joined = cat(groups_out, dim=-1) if groups > 1 else groups_out[0]
    out = joined.permute(0, 3, 1, 2)
    return out.squeeze(0) if input.ndim == 3 else out


def _divisors(shape, geometry, mapping, count, start, include_pad, override):
    if override is not None:
        return integer("divisor", override, 1, 2**31-1)
    (oh, ow), (kh, kw), (sh, sw), (ph, pw), _ = geometry
    h, w = shape[-2:]
    width = kh*kw
    if include_pad and (oh-1)*sh+kh <= h+2*ph and (ow-1)*sw+kw <= w+2*pw:
        return width
    positions = memoryview(mapping).cast("I")
    result = []
    for i in range(count):
        if include_pad:
            y, x = divmod((start+i) % (oh*ow), ow)
            result.append(min(h+2*ph-y*sh, kh) * min(w+2*pw-x*sw, kw))
        else:
            valid = sum(p != _layout.PADDING for p in positions[i*width:(i+1)*width])
            require(valid, "empty average-pooling window")
            result.append(valid)
    return Tensor(result)


def _pool(input, kernel_size, stride, padding, dilation, ceil_mode, maximum,
          return_indices=False, count_include_pad=True, divisor_override=None):
    input = as_tensor(input)
    x = _image(input)
    n, c, h, w = x.shape
    planes = (n*c, 1, h, w)
    geometry = _geometry(planes, kernel_size, kernel_size if stride is None else stride,
                         padding, dilation, ceil_mode)
    require(all(p <= k//2 for p, k in zip(geometry[3], geometry[1], strict=True)),
            "pool padding exceeds half the kernel extent")
    oh, ow = geometry[0]
    width = integer("elements in a pooling window", math.prod(geometry[1]), 1, 4096)
    shape = _layout.shape(input.shape[:-2] + (oh, ow))
    rows = math.prod(shape)
    require(width*rows <= _layout.MAX_CELLS, "pooling patches exceed graph limit")
    values, indices = [], []
    for start in range(0, rows, 4096):
        count = min(4096, rows-start)
        positions = _map(planes, geometry, (0, 1), start, count, maximum)
        patch = x._route((count, width), positions)
        if maximum:
            values.append(patch._rows(Op.MAX, 1))
            if return_indices:
                local = patch.argmax(1).tolist()
                offsets = memoryview(positions).cast("I")
                ids = [offsets[i*width + int(j)] % (h*w) for i, j in enumerate(local)]
                indices.append(Tensor(ids))
        else:
            divisors = _divisors(planes, geometry, positions, count, start,
                                 count_include_pad, divisor_override)
            values.append(patch.sum(1) / divisors)
    out = _join(values, shape)
    return (out, _join(indices, shape)) if return_indices else out


def max_pool2d(input, kernel_size, stride=None, padding=0, dilation=1,
               ceil_mode=False, return_indices=False):
    return _pool(input, kernel_size, stride, padding, dilation, ceil_mode, True, return_indices)


def avg_pool2d(input, kernel_size, stride=None, padding=0, ceil_mode=False,
               count_include_pad=True, divisor_override=None):
    return _pool(input, kernel_size, stride, padding, 1, ceil_mode, False,
                 count_include_pad=count_include_pad, divisor_override=divisor_override)


def adaptive_avg_pool2d(input, output_size):
    input = as_tensor(input)
    x = _image(input)
    n, c, h, w = x.shape
    if isinstance(output_size, (list, tuple)) and len(output_size) == 2:
        output_size = tuple(d if d is not None else n for d, n in
                            zip(output_size, (h, w), strict=True))
    oh, ow = pair(output_size, "output size")
    if (oh, ow) == (1, 1):
        return input.mean((-2, -1), keepdim=True)
    if h % oh == 0 and w % ow == 0:
        return avg_pool2d(input, (h//oh, w//ow))
    shape = _layout.shape(input.shape[:-2] + (oh, ow))
    # Uneven bins may overlap. Group equal extents into one reduction using
    # zero padding for the ragged edge and the exact valid-element count.
    def bins(source, target):
        return [(i*source//target, ((i+1)*source + target-1)//target) for i in range(target)]

    vertical = bins(h, oh)
    horizontal = bins(w, ow)
    width = max(b-a for a, b in vertical) * max(b-a for a, b in horizontal)
    require(width <= 4096 and width*n*c*oh*ow <= _layout.MAX_CELLS,
            "adaptive pooling exceeds the graph layout limit")
    outputs = []
    rows = math.prod(shape)
    for start in range(0, rows, 4096):
        size = min(4096, rows-start)
        offsets = array("I")
        divisors = []
        for row in range(start, start+size):
            plane, index = divmod(row, oh*ow)
            y, col = divmod(index, ow)
            top, bottom = vertical[y]
            left, right = horizontal[col]
            extent = (bottom-top)*(right-left)
            for i in range(top, bottom):
                base = (plane*h+i)*w
                offsets.extend(range(base+left, base+right))
            divisors.append(extent)
            offsets.extend([_layout.PADDING]*(width-extent))
        patch = x._route((size, width), offsets.tobytes())
        outputs.append(patch.sum(1) / Tensor(divisors))
    return _join(outputs, shape)


def single(value, name, *, low=1):
    dims = (value,) if type(value) is int else value
    require(type(dims) in (list, tuple) and len(dims) == 1, f"expected a single {name}")
    return (integer(name, dims[0], low, 4096),)


def _signal(input):
    x = as_tensor(input)
    require(isinstance(x, Tensor) and x.ndim in (2, 3), "expected (C, L) or (N, C, L) input")
    return x


def pad_input(input, padding, mode, kernel, dilation):
    """Gather nonzero padding, including repeated edges in the gradient."""
    x = as_tensor(input)
    dims = len(kernel)
    require(isinstance(x, Tensor) and x.ndim in (dims+1, dims+2),
            "expected channels, spatial dimensions and an optional batch")
    for i, (size, spacing) in enumerate(zip(kernel, dilation, strict=True)):
        if padding == "same":
            total = (size-1)*spacing
            left, right = total//2, total-total//2
        else:
            left = right = 0 if padding == "valid" else padding[i]
        if not (left or right):
            continue
        axis = i-dims
        n = x.shape[axis]
        require(n + left + right <= 4096, "materialized padded length exceeds 4,096")
        positions = range(-left, n+right)
        if mode == "reflect":
            require(max(left, right) < n, "reflection padding must be shorter than the input")
            ids = [abs(j) if j < n else 2*n-2-j for j in positions]
        elif mode == "replicate":
            ids = [max(0, min(j, n-1)) for j in positions]
        else:
            require(mode == "circular" and max(left, right) <= n,
                    "circular padding may wrap at most once")
            ids = [j % n for j in positions]
        x = x.index_select(axis, ids)
    return x


def conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """Cross-correlate (N,C,L) or (C,L) using one-row image patches."""
    require(isinstance(weight, Tensor) and weight.ndim == 3, "expected a rank-3 filter")
    require(bias is None or isinstance(bias, Tensor), "expected a numeric bias")
    if isinstance(padding, str):
        require(padding in ("same", "valid"), "expected same, valid or numeric padding")
    else:
        padding = (0, *single(padding, "padding", low=0))
    out = conv2d(_signal(input).unsqueeze(-2), weight.unsqueeze(-2), bias,
                 (1, *single(stride, "stride")), padding, (1, *single(dilation, "dilation")), groups)
    return out.squeeze(-2)


def _pool1d(input, kernel_size, stride, padding, ceil_mode, maximum, dilation=1,
            return_indices=False, count_include_pad=True):
    require(all(type(v) is bool for v in (ceil_mode, return_indices, count_include_pad)),
            "expected boolean pooling options")
    result = _pool(_signal(input).unsqueeze(-2), (1, *single(kernel_size, "kernel size")),
                   None if stride is None else (1, *single(stride, "stride")),
                   (0, *single(padding, "padding", low=0)), (1, *single(dilation, "dilation")),
                   ceil_mode, maximum, return_indices, count_include_pad)
    if return_indices:
        return result[0].squeeze(-2), result[1].squeeze(-2)
    return result.squeeze(-2)


def max_pool1d(input, kernel_size, stride=None, padding=0, dilation=1,
               ceil_mode=False, return_indices=False):
    return _pool1d(input, kernel_size, stride, padding, ceil_mode, True, dilation, return_indices)


def avg_pool1d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True):
    return _pool1d(input, kernel_size, stride, padding, ceil_mode, False,
                   count_include_pad=count_include_pad)


def adaptive_avg_pool1d(input, output_size):
    size = (1, *single(output_size, "output size"))
    return adaptive_avg_pool2d(_signal(input).unsqueeze(-2), size).squeeze(-2)
