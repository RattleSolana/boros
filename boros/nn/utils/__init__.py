# SPDX-License-Identifier: Apache-2.0
"""Gradient clipping and recurrent sequence utilities."""

import math

from boros_run.records import require
from ..._graph import evaluate
from ...data import number
from ...tensor import Tensor, stack
from . import rnn as rnn


def _active(parameters):
    params = [parameters] if isinstance(parameters, Tensor) else list(parameters)
    require(all(isinstance(p, Tensor) for p in params), "expected tensors")
    return [p for p in dict.fromkeys(params) if p.grad is not None]


def _publish(params, values):
    if not params:
        return
    evaluate([v._node for v in values])
    updates = [v.detach() for v in values]
    for p, value in zip(params, updates, strict=True):
        if p.grad.is_leaf:
            p.grad.copy_(value)
        else:
            p.grad = value


def get_total_norm(tensors, norm_type=2.0, error_if_nonfinite=False, foreach=None):
    """Return a detached L1, L2 or infinity norm. All graph results must be finite."""
    require(foreach in (None, False), "foreach kernels are unsupported")
    values = [tensors] if isinstance(tensors, Tensor) else list(tensors)
    require(all(isinstance(t, Tensor) for t in values), "expected tensors")
    require(norm_type in (1, 2, math.inf), "supported norms are 1, 2 and infinity")
    if not values:
        return Tensor(0)
    parts = [t.detach() for t in values]
    if norm_type == math.inf:
        result = stack([x.abs().max() for x in parts]).max()
    elif norm_type == 1:
        result = sum(x.abs().sum() for x in parts)
    else:
        result = sum(x.square().sum() for x in parts).sqrt()
    return result.detach()


def clip_grad_norm_(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False, foreach=None):
    """Clip by the global norm of present gradients and return the norm before clipping."""
    params = _active(parameters)
    high = number("maximum norm", max_norm, 0)
    total = get_total_norm([p.grad for p in params], norm_type, error_if_nonfinite, foreach)
    factor = min(1.0, high / (total.item()+1.e-6))
    if factor < 1.0:
        _publish(params, [p.grad * factor for p in params])
    return total


def clip_grad_value_(parameters, clip_value, foreach=None):
    """Clamp present gradients to the symmetric interval [-clip_value, clip_value]."""
    require(foreach in (None, False), "foreach kernels are unsupported")
    params = _active(parameters)
    high = number("clip value", clip_value, 0)
    _publish(params, [p.grad.clamp(-high, high) for p in params])
