# SPDX-License-Identifier: Apache-2.0
"""First-order CPU reductions on the checked binary64 graph.

An empty dimension tuple reduces all axes. Variance corrections are integers
from zero to one less than the sample count. Equal extrema retain the first
winning bit pattern, including the sign of zero.
"""

from collections import namedtuple
import math

from boros_run.records import require
from . import _layout
from ._graph import Node, Op, is_grad_enabled
from .data import integer

Minimum = namedtuple("Minimum", "values indices")


def _axes(x, dim, keepdim, *, single=False):
    from .tensor import Tensor
    require(isinstance(x, Tensor), "expected a numeric tensor")
    require(type(keepdim) is bool, "keepdim must be boolean")
    require(dim is None or type(dim) is int or (not single and isinstance(dim, (list, tuple))),
            "expected integer reduction dimensions")
    if isinstance(dim, (tuple, list)):
        require(len(dim) <= max(1, x.ndim), "too many reduction dimensions")
    return _layout.axes(dim, x.ndim)


def _finish(value, axes, keepdim):
    if keepdim:
        return value
    shape = tuple(n for i, n in enumerate(value.shape) if i not in axes)
    return value._reshape_if_needed(shape)


def _forward(op, shape, *values):
    """Non-differentiable instructions whose inputs stay live across repeated steps."""
    from .tensor import Tensor
    return Tensor._from(Node(op, shape, tuple(x._node for x in values), False))


def _stop(x):
    return _forward(Op.STOP_GRADIENT, x.shape, x) if x.requires_grad else x


def _equal(x, y):
    if x.shape != y.shape:
        y = y._broadcast_to(x.shape)
    return _forward(Op.EQ, x.shape, x, y)


def _peak(x, axes):
    if len(axes) == x.ndim:
        return x.max(keepdim=True)
    for axis in sorted(axes, reverse=True):
        x = x._rows(Op.MAX, axis, True)
    return x


def _extreme(x, axes, keepdim):
    if not x.requires_grad or not is_grad_enabled():
        return _finish(_peak(x, axes), axes, keepdim)
    # The residual is exactly +0 even at the binary64 input bounds. Subtract
    # it to preserve a winning -0. Only the tied entries share the pullback.
    fixed = _stop(x)
    best = _peak(fixed, axes)
    tied = _equal(fixed, best)
    delta = ((fixed - x) * tied).sum(axes, True)
    return _finish(best - delta / tied.sum(axes, True), axes, keepdim)


def amax(input, dim=None, keepdim=False):
    """Maximum across one or more dimensions, sharing gradients equally at ties."""
    return _extreme(input, _axes(input, dim, keepdim), keepdim)


def amin(input, dim=None, keepdim=False):
    """Minimum across one or more dimensions, sharing gradients equally at ties."""
    axes = _axes(input, dim, keepdim)
    return -_extreme(-input, axes, keepdim)


def _first(x, dim, keepdim):
    from .tensor import arange
    x = _stop(x)
    if dim is not None:
        return x._rows(Op.ARGMAX, dim, keepdim, emit=_forward)
    # Physical rows never exceed 4096 columns. Select the first winning
    # column of the first winning row without a host index read.
    shape = (1,)*x.ndim if keepdim else ()
    matrix = x._reshape_if_needed(_layout.matrix(x.shape))
    m, n = matrix.shape
    if m == 1 or n == 1:
        return _forward(Op.ARGMAX, shape, matrix if m == 1 else matrix.T)
    row = _forward(Op.ARGMAX, (), matrix._rows(Op.MAX, 1))
    cols = _forward(Op.ARGMAX, (m, 1), matrix).reshape(m)
    idx = row*n + (_equal(arange(m), row)*cols).sum()
    return idx._reshape_if_needed(shape)


def argmin(input, dim=None, keepdim=False):
    """Return the first minimum index per slice, stored as binary64."""
    _axes(input, dim, keepdim, single=True)
    return _first(-input, dim, keepdim)


def min(input, dim=None, keepdim=False):
    """Share all-element minimum gradients, or return first minima and indices by axis."""
    axes = _axes(input, dim, keepdim, single=True)
    negated = -input
    if dim is None:
        return -_extreme(negated, axes, keepdim)
    values = -negated._rows(Op.MAX, dim, keepdim)
    return Minimum(values, _first(negated, dim, keepdim))


def logsumexp(input, dim, keepdim=False):
    """Stably reduce log(sum(exp(input))) along the selected axes."""
    require(dim is not None, "logsumexp needs a dimension or tuple of dimensions")
    axes = _axes(input, dim, keepdim)
    peak = _stop(_peak(input, axes))
    # Two opposite in-range inputs can differ by twice the runtime limit.
    # Halve before subtraction, then square the exponentials of the shifts.
    weights = (input*.5 - peak*.5).exp().square()
    return _finish(peak + weights.sum(axes, True).log(), axes, keepdim)


def _moments(input, dim, keepdim, correction, *, root):
    from .tensor import zeros
    axes = _axes(input, dim, keepdim)
    count = math.prod(input.shape[i] for i in axes)
    divisor = count - integer("variance correction", correction, 0, count-1)
    # Center before averaging to make a constant slice exact. The midpoint
    # bounds every deviation even at opposite extremes of the input domain.
    track = input.requires_grad and is_grad_enabled()
    fixed = _stop(input) if track else input
    high, low = _peak(fixed, axes), -_peak(-fixed, axes)
    anchor = high*.5 + low*.5
    # Reuse both bounds instead of a third pass over all absolute deviations.
    upper, lower = high - anchor, anchor - low
    scale = upper + (lower - upper).relu()
    scale = scale + _equal(scale, zeros(()))
    normalized = (fixed - anchor) / scale
    mean = normalized.mean(axes, True)
    center = anchor + mean*scale
    diff = normalized - mean
    variance = diff.square().sum(axes, True) / divisor
    size = variance.sqrt() if root else variance
    spread = size*scale if root else size*scale*scale
    if track:
        # A zero-valued edge carries the first-order derivatives. Use the
        # normalized residuals to avoid sqrt'(0), gradient overflow at large
        # scales, and vanishing variance gradients when the square underflows.
        delta = input - fixed
        if root:
            slope = diff / (size + _equal(size, zeros(()))) / divisor
        else:
            slope = diff * scale * (2./divisor)
        spread = spread + (slope*delta).sum(axes, True)
        center = center + delta.mean(axes, True)
    return _finish(spread, axes, keepdim), _finish(center, axes, keepdim)


def std_mean(input, dim=None, keepdim=False, *, correction=1):
    """Return the standard deviation and mean from the same reduction."""
    return _moments(input, dim, keepdim, correction, root=True)


def std(input, dim=None, keepdim=False, *, correction=1):
    """Standard deviation with a zero pullback on constant slices."""
    return std_mean(input, dim, keepdim, correction=correction)[0]


def var_mean(input, dim=None, keepdim=False, *, correction=1):
    """Return the variance and mean from the same reduction."""
    return _moments(input, dim, keepdim, correction, root=False)
