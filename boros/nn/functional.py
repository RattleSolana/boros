# SPDX-License-Identifier: Apache-2.0
"""Functional layers and losses built from the checked graph operations."""

from array import array
import math

from boros_run.records import require
from ..data import classes, integer, number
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
    """Normalize the last axis, using population variance."""
    dims = (normalized_shape,) if type(normalized_shape) is int else tuple(normalized_shape)
    require(input.ndim and dims == input.shape[-1:], "expected a matching final dimension")
    eps = number("epsilon", eps, 0)
    require(eps > 0, "layer norm needs a positive epsilon")
    centered = input - input.mean(-1, keepdim=True)
    out = centered / (centered.square().mean(-1, keepdim=True) + eps).sqrt()
    if weight is not None:
        require(weight.shape == dims, "layer norm weight shape mismatch")
        out = out * weight
    if bias is not None:
        require(bias.shape == dims, "layer norm bias shape mismatch")
        out = out + bias
    return out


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
