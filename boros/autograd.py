# SPDX-License-Identifier: Apache-2.0
"""First-order reverse mode on the checked graph executor."""

import struct

from boros_run.records import require
from ._graph import evaluate, reverse_order
from .tensor import Tensor, as_tensor


def _seed(output, gradient):
    require(isinstance(output, Tensor) and output.requires_grad, "output does not require gradients")
    if gradient is None:
        require(output.numel() == 1, "a non-scalar output needs an explicit gradient")
        return struct.pack("<d", 1.0)
    seed = as_tensor(gradient)
    require(seed.shape == output.shape, "gradient shape must match the output")
    return seed._node.read()


def backward(output, gradient=None, *, retain_graph=False):
    """Accumulate one seeded VJP. Leave existing gradients alone on failure."""
    seed = _seed(output, gradient)
    raw = evaluate([output._node], seed=seed, retain_graph=retain_graph)
    grads = {}
    sums = []
    for node, payload in raw.items():
        delta = Tensor._leaf(node.shape, payload)
        if node.gradient is not None:
            delta = node.gradient + delta
            sums.append(delta._node)
        grads[node] = delta
    # Accumulation across calls also goes through checked binary64 addition.
    if sums:
        evaluate(sums)
    for node, value in grads.items():
        node.gradient = value.detach()


def grad(outputs, inputs, grad_outputs=None, *, retain_graph=False, allow_unused=False):
    """Compute derivatives of one output without accumulating into .grad."""
    seed = _seed(outputs, grad_outputs)
    values = (inputs,) if isinstance(inputs, Tensor) else tuple(inputs)
    require(values and all(isinstance(x, Tensor) and x.requires_grad for x in values),
            "all requested inputs must require gradients")
    nodes = {x._node for x in values}
    _, active = reverse_order(outputs._node)
    reachable = nodes.intersection(active)
    require(allow_unused or nodes == reachable, "an input is not connected to this output")
    result = evaluate([outputs._node], seed=seed, requested=reachable, retain_graph=retain_graph)
    return tuple(Tensor._leaf(x.shape, result[x._node]) if x._node in result else None
                 for x in values)
