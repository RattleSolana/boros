# SPDX-License-Identifier: Apache-2.0
"""Functional layers and losses built from the checked graph operations."""

from array import array
from numbers import Real
from warnings import warn
import math

from boros_run.records import require
from .._graph import Node, Op, evaluate
from .._mask import Mask
from ..data import integer, number
from ._attention import scaled_dot_product_attention as scaled_dot_product_attention
from ._spatial import (
    adaptive_avg_pool1d as adaptive_avg_pool1d,
    adaptive_avg_pool2d as adaptive_avg_pool2d,
    avg_pool1d as avg_pool1d,
    avg_pool2d as avg_pool2d,
    conv1d as conv1d,
    conv2d as conv2d,
    fold as fold,
    max_pool1d as max_pool1d,
    max_pool2d as max_pool2d,
    unfold as unfold,
)
from .. import _layout
from ..tensor import Tensor, _indices, _lower_bound, _RNG, _random, as_tensor


def linear(input, weight, bias=None):
    require(weight.ndim == 2 and input.ndim and input.shape[-1] == weight.shape[1],
            "linear expects weight shaped (out_features, in_features)")
    out = input @ weight.T
    if bias is None:
        return out
    require(bias.shape == (weight.shape[0],), "expected one bias per output feature")
    return out + bias


def relu(input):
    return input.relu()


def sigmoid(input):
    return input.sigmoid()


def tanh(input):
    return input.tanh()


def softmax(input, dim=-1):
    return input.softmax(dim)


def log_softmax(input, dim=-1):
    return input.log_softmax(dim)


def silu(input):
    return input * input.sigmoid()


def gelu(input, *, approximate="tanh"):
    require(approximate == "tanh", "GELU currently supports the tanh approximation")
    return (input * 0.5) * (1.0 + (math.sqrt(2 / math.pi) * (input + .044715 * input**3)).tanh())


def _norm_shape(normalized_shape):
    if type(normalized_shape) is int:
        normalized_shape = (normalized_shape,)
    try:
        dims = tuple(normalized_shape)
    except TypeError as exc:
        raise ValueError("expected an integer or a sequence of normalized dimensions") from exc
    require(1 <= len(dims) <= 8, "expected 1 to 8 normalized axes")
    return _layout.shape(dims)


def _norm_axes(input, normalized_shape):
    dims = _norm_shape(normalized_shape)
    require(isinstance(input, Tensor) and dims == input.shape[-len(dims):],
            "expected matching trailing dimensions")
    return dims, tuple(range(input.ndim-len(dims), input.ndim))


def rms_norm(input, normalized_shape, weight=None, eps=None):
    """Scale trailing axes by their root mean square and an optional weight."""
    dims, axes = _norm_axes(input, normalized_shape)
    eps = math.ulp(1.) if eps is None else number("epsilon", eps, 0)
    if weight is not None:
        require(isinstance(weight, Tensor) and weight.shape == dims, "RMS norm weight shape mismatch")
    scaled = input / (input.square().mean(axes, keepdim=True) + eps).sqrt()
    return scaled if weight is None else scaled * weight


def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    """Normalize trailing axes, using population variance."""
    dims, axes = _norm_axes(input, normalized_shape)
    eps = number("epsilon", eps, 0)
    require(eps > 0, "layer norm needs a positive epsilon")
    centered = input - input.mean(axes, keepdim=True)
    out = centered / (centered.square().mean(axes, keepdim=True) + eps).sqrt()
    if weight is not None:
        require(weight.shape == dims, "layer norm weight shape mismatch")
        out = out * weight
    if bias is not None:
        require(bias.shape == dims, "layer norm bias shape mismatch")
        out = out + bias
    return out


def _affine(value, weight, bias, shape):
    if weight is not None:
        value = value * weight.reshape(shape)
    if bias is not None:
        value = value + bias.reshape(shape)
    return value


def _channels(input, weight, bias, eps):
    require(input.ndim >= 2, "expected a batch and a channels dimension")
    c = input.shape[1]
    for param in (weight, bias):
        require(param is None or param.shape == (c,), "expected one parameter per channel")
    eps = number("epsilon", eps, 0)
    require(eps > 0, "expected positive epsilon")
    return c, (1, c) + (1,)*(input.ndim-2), eps


def batch_norm(input, running_mean, running_var, weight=None, bias=None,
               training=False, momentum=0.1, eps=1e-5):
    """Normalize each channel. Update both running estimates together."""
    c, shape, eps = _channels(input, weight, bias, eps)
    momentum = number("momentum", momentum, 0, 1)
    if running_mean is None and running_var is None:
        require(training, "evaluation needs running statistics")
    else:
        for stat in (running_mean, running_var):
            require(isinstance(stat, Tensor) and stat.shape == (c,) and stat.is_leaf
                    and not stat.requires_grad, "expected detached running statistics per channel")
        require(running_mean is not running_var, "running statistics must be distinct")
    if training:
        count = input.numel() // c
        require(count > 1, "batch normalization needs multiple values per channel")
        axes = (0, *range(2, input.ndim))
        mean = input.mean(axes, True)
        centered = input - mean
        variance = centered.square().mean(axes, True)
    else:
        centered = input - running_mean.reshape(shape)
        variance = running_var.reshape(shape)
    value = _affine(centered / (variance + eps).sqrt(), weight, bias, shape)
    if training and running_mean is not None:
        # Normalization uses the population variance. The running estimate
        # uses the sample variance, including the sample-count correction.
        m = running_mean * (1-momentum) + mean.reshape(c) * momentum
        v = running_var * (1-momentum) + variance.reshape(c) * (count/(count-1)) * momentum
        evaluate([value._node, m._node, v._node])
        running_mean._replace(m._node.read())
        running_var._replace(v._node.read())
    return value


def group_norm(input, num_groups, weight=None, bias=None, eps=1e-5):
    c, shape, eps = _channels(input, weight, bias, eps)
    groups = integer("groups", num_groups, 1, c)
    require(c % groups == 0, "channels must be divisible by groups")
    require(input.numel() // groups > 1, "expected multiple values per group across the batch")
    rows = input.reshape(input.shape[0], groups, c//groups, *input.shape[2:])
    axes = tuple(range(2, rows.ndim))
    centered = rows - rows.mean(axes, True)
    out = centered / (centered.square().mean(axes, True) + eps).sqrt()
    return _affine(out.reshape(input.shape), weight, bias, shape)


def dropout(input, p=0.5, training=True):
    p = number("dropout probability", p, 0, 1)
    if not training or not p:
        return input
    if p == 1:
        return input * 0.0
    scale = 1.0 / (1.0 - p)
    mask = _random(input.shape, lambda: 0.0 if _RNG.random() < p else scale)
    return input * mask


def _reduce(values, reduction):
    require(reduction in ("none", "mean", "sum"), "expected reduction none, sum or mean")
    if reduction == "none":
        return values
    return values.mean() if reduction == "mean" else values.sum()


def _residual(input, target, name):
    input, target = as_tensor(input), as_tensor(target)
    require(isinstance(input, Tensor) and isinstance(target, Tensor), "expected numeric tensors")
    error = input - target
    if input.shape != target.shape:
        warn(f"{name} broadcasts input {input.shape} and target {target.shape} "
             f"to {error.shape}. Use matching shapes for elementwise targets.", stacklevel=3)
    return error


def mse_loss(input, target, reduction="mean"):
    return _reduce(_residual(input, target, "mse_loss").square(), reduction)


def l1_loss(input, target, reduction="mean"):
    """Absolute error with zero derivative at a perfect match."""
    return _reduce(_residual(input, target, "l1_loss").abs(), reduction)


def _threshold(name, value):
    require(isinstance(value, Real), f"{name} must be a real scalar")
    value = number(name, value, 0)
    require(name != "delta" or value > 0, "delta must be positive")
    return value


def _robust(distance, limit, *, smooth):
    # With d = abs(error) and q = min(d, limit), Huber is q*(d - q/2).
    # The pullback through q vanishes. Inside the threshold d-q is zero,
    # and outside it q is constant. The slopes agree at the boundary.
    # Keep q live for repeated optimizer steps but skip that reverse edge.
    # This also avoids evaluating d/limit on the linear tail for tiny beta.
    q = -_lower_bound(-distance, -limit)
    q = Tensor._from(Node(Op.STOP_GRADIENT, q.shape, (q._node,), False))
    slope = q / limit if smooth and limit != 1. else q
    return slope * (distance - .5*q)


def smooth_l1_loss(input, target, reduction="mean", beta=1.):
    """Quadratic inside beta and unit-slope outside. Zero beta selects L1."""
    beta = _threshold("beta", beta)
    distance = _residual(input, target, "smooth_l1_loss").abs()
    return _reduce(_robust(distance, beta, smooth=True) if beta else distance, reduction)


def huber_loss(input, target, reduction="mean", delta=1.):
    """Half the squared error inside delta and linear with slope delta outside."""
    delta = _threshold("delta", delta)
    distance = _residual(input, target, "huber_loss").abs()
    return _reduce(_robust(distance, delta, smooth=False), reduction)


def one_hot(labels, num_classes=-1):
    """Append one axis of detached binary64 indicators to exact class indices."""
    labels = as_tensor(labels)
    require(isinstance(labels, Tensor) and not labels.requires_grad, "expected class indices")
    values = memoryview(labels._node.read()).cast("d")
    if num_classes == -1:
        num_classes = int(max(values)) + 1
    integer("class count", num_classes, 1, 4096)
    shape = _layout.shape(labels.shape + (num_classes,))
    bits = array("d", [0.0]) * math.prod(shape)
    for i, value in enumerate(values):
        require(value.is_integer() and 0 <= value < num_classes, "invalid class index")
        bits[i*num_classes + int(value)] = 1.0
    return Tensor._leaf(shape, bits.tobytes())


def _categorical(input, target, weight, ignore_index, reduction, smooth, log_input):
    require(input.ndim, "expected class scores")
    target = as_tensor(target)
    require(isinstance(target, Tensor), "expected class indices or probabilities")
    require(reduction in ("none", "mean", "sum"), "unknown reduction")
    integer("ignore index", ignore_index, -(2**53), 2**53)
    axis = 0 if input.ndim == 1 else 1
    order = tuple(i for i in range(input.ndim) if i != axis) + (axis,)
    logits = input if axis == input.ndim-1 else input.permute(order)
    width = logits.shape[-1]
    if weight is not None:
        weight = as_tensor(weight)
        require(isinstance(weight, Tensor) and not weight.requires_grad and weight.shape == (width,),
                "expected one fixed weight per class")
    logp = logits if log_input else logits.log_softmax(-1)
    if target.shape == input.shape and not log_input:
        require(ignore_index < 0, "ignore_index requires index targets")
        prob = target if axis == input.ndim-1 else target.permute(order)
        if smooth:
            prob = prob * (1-smooth) + smooth / width
        weighted = prob if weight is None else prob * weight
        return _reduce(-(logp * weighted).sum(-1), reduction)

    shape = logits.shape[:-1]
    require(target.shape == shape and not target.requires_grad, "expected one class index per position")
    # A missing target uses the same no-edge sentinel as padded image patches.
    # This saves a dense one-hot target for every word in a sequence.
    count = target.numel()
    positions = array("I", [_layout.PADDING]) * count
    ids = positions[:] if weight is not None else None
    ignored = bytearray(count) if smooth else None
    for i, label in enumerate(memoryview(target._node.read()).cast("d")):
        if label == ignore_index:
            count -= 1
            if smooth:
                ignored[i] = 1
            continue
        if not (label.is_integer() and 0 <= label < width):
            raise ValueError("invalid class index")
        index = int(label)
        positions[i] = i*width + index
        if weight is not None:
            ids[i] = index
    losses = -logp._route(shape, positions.tobytes())
    if weight is not None:
        scale = weight._route(shape, ids.tobytes())
        losses = losses * scale
        count = scale.sum()
    if smooth:
        uniform = -(logp if weight is None else logp * weight).sum(-1)
        if any(ignored):
            uniform = uniform.masked_fill(Mask._make(shape, ignored), 0.)
        losses = losses * (1-smooth) + uniform * (smooth/width)
    if reduction == "mean":
        require(weight is not None or count, "no contributing class labels")
        return losses.sum() / count
    return _reduce(losses, reduction)


def cross_entropy(input, target, weight=None, *, ignore_index=-100, reduction="mean",
                  label_smoothing=0.0):
    """Categorical loss for (C,) or (N,C,...) logits, including token and image labels."""
    if isinstance(weight, str):
        # The original CPU API accepted the reduction as the third argument.
        reduction, weight = weight, None
    smooth = number("label smoothing", label_smoothing, 0, 1)
    return _categorical(input, target, weight, ignore_index, reduction, smooth, False)


def nll_loss(input, target, weight=None, *, ignore_index=-100, reduction="mean"):
    return _categorical(input, target, weight, ignore_index, reduction, 0.0, True)


def binary_cross_entropy_with_logits(input, target, reduction="mean"):
    """Stable softplus with derivative 1/2 at a zero logit."""
    target = as_tensor(target)
    require(target.shape == input.shape, "binary targets must match the logits")
    # max(x,0) + log(1 + exp(-abs(x))) with abs(x) = 2*relu(x) - x.
    # Using the same ReLU twice gives the correct subexpression at x=0.
    positive = input.relu()
    softplus = positive + (1 + (input - 2 * positive).exp()).log()
    return _reduce(softplus - input * target, reduction)


def embedding(input, weight, padding_idx=None):
    """Select rows. Repeated IDs add their gradients in occurrence order."""
    require(weight.ndim == 2, "expected a two-dimensional embedding table")
    rows, width = weight.shape
    shape, ids = _indices(input, rows)
    shape = _layout.shape(shape + (width,))
    positions = _layout.select_map(weight.shape, 0, ids)
    out = weight._route(shape, positions)
    if padding_idx is None:
        return out
    pad = integer("padding index", padding_idx, -rows, rows-1) % rows
    if pad not in ids or not out.requires_grad:
        return out
    # Weight decay or another use of the table can change this row between
    # optimizer.run steps. Read it on the tape while blocking its pullback.
    row = weight[pad]
    padding = Tensor._from(Node(Op.STOP_GRADIENT, row.shape, (row._node,), False))
    mask = Tensor._leaf(shape[:-1] + (1,), array("d", (float(i == pad) for i in ids)).tobytes())
    return out * (1.0 - mask) + padding * mask
