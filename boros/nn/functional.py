# SPDX-License-Identifier: Apache-2.0
"""Functional layers and losses built from the checked graph operations."""

from array import array
import math

from boros_run.records import require
from .._graph import evaluate
from ..data import classes, integer, number
from ._attention import scaled_dot_product_attention as scaled_dot_product_attention
from ._spatial import (
    adaptive_avg_pool2d as adaptive_avg_pool2d,
    avg_pool2d as avg_pool2d,
    conv2d as conv2d,
    fold as fold,
    max_pool2d as max_pool2d,
    unfold as unfold,
)
from .. import _layout
from ..tensor import Tensor, _indices, _RNG, _random, as_tensor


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


def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    """Normalize trailing axes, using population variance."""
    dims = (normalized_shape,) if type(normalized_shape) is int else tuple(normalized_shape)
    require(dims and dims == input.shape[-len(dims):], "expected matching trailing dimensions")
    axes = tuple(range(input.ndim-len(dims), input.ndim))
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


def mse_loss(input, target, reduction="mean"):
    return _reduce((input - as_tensor(target)).square(), reduction)


def one_hot(labels, num_classes):
    """Build detached binary64 targets from exact class indices."""
    integer("class count", num_classes, 1, 4096)
    labels = as_tensor(labels)
    require(labels.ndim <= 1 and not labels.requires_grad, "expected scalar or vector class indices")
    values = labels.tolist() if labels.ndim else [labels.item()]
    raw = b"".join(classes(values, num_classes))
    return Tensor._leaf(labels.shape + (num_classes,), raw)


def cross_entropy(input, target, reduction="mean", *, label_smoothing=0.0):
    """Stable categorical loss for (C,) and (N,C) logits."""
    require(input.ndim in (1, 2), "expected a vector or batch of logits")
    target = as_tensor(target)
    if target.shape != input.shape:
        require(target.shape == input.shape[:-1], "expected one class index per example")
        target = one_hot(target, input.shape[-1])
    smooth = number("label smoothing", label_smoothing, 0, 1)
    if smooth:
        target = target * (1 - smooth) + smooth / input.shape[-1]
    losses = -(input.log_softmax(-1) * target).sum(-1)
    return _reduce(losses, reduction)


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
    if pad not in ids:
        return out
    # Keep the stored row for padding, even if imported weights made it
    # nonzero. Its value is a constant as far as the pullback is concerned.
    mask = Tensor._leaf(shape[:-1] + (1,), array("d", (float(i == pad) for i in ids)).tobytes())
    return out * (1.0 - mask) + weight.detach()[pad] * mask
