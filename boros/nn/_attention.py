# SPDX-License-Identifier: Apache-2.0
"""Attention with finite score biases and explicit visibility masks."""

from array import array
from functools import lru_cache
import math

from boros_run.records import require
from .. import _layout
from .._graph import Op
from .._mask import Mask, triangular
from ..data import number
from ..tensor import Tensor, _join, _matrix_block, _result, as_tensor


def _flags(bits):
    return array("d", map(float, bits)).tobytes()


_cached_flags = lru_cache(maxsize=16)(_flags)


def _masked_softmax(scores, visible):
    """Every row is evaluated in Rattle, including a completely hidden row."""
    shape = scores.shape
    mask = visible.expand(shape)
    if mask._flags is not None:
        flags = mask._tensor()
    else:
        convert = _cached_flags if mask.numel() <= 131072 else _flags
        flags = Tensor._leaf(shape, convert(mask._bits))
    width = shape[-1]
    rows = scores.numel() // width
    if rows <= 4096:
        return _result(Op.MASKED_SOFTMAX, shape, scores, flags)
    pieces = []
    for start in range(0, rows, 4096):
        size = min(4096, rows-start)
        x = _matrix_block(scores, start, size, width)
        m = _matrix_block(flags, start, size, width)
        pieces.append(_result(Op.MASKED_SOFTMAX, (size, width), x, m))
    return _join(pieces, shape)


def _repeat_heads(x, heads):
    count = x.shape[-3]
    require(heads % count == 0, "the key head count must divide the query head count")
    if heads == count:
        return x
    return x.index_select(-3, [i*count//heads for i in range(heads)])


def attention(query, key, value, masks, causal, p, *, scale=None, gqa=False, block=False):
    from .functional import dropout

    require(all(isinstance(t, Tensor) and t.ndim >= 2 for t in (query, key, value)),
            "expected query, key and value with sequence and feature axes")
    require(query.shape[-1] == key.shape[-1], "query and key widths must match")
    require(key.shape[-2] == value.shape[-2], "key and value lengths must match")
    if gqa:
        require(min(query.ndim, key.ndim, value.ndim) >= 3 and key.shape[-3] == value.shape[-3],
                "grouped attention needs matching key and value head counts")
        key = _repeat_heads(key, query.shape[-3])
        value = _repeat_heads(value, query.shape[-3])
    factor = 1 / math.sqrt(query.shape[-1]) if scale is None else number("scale", scale)
    scores = (query @ key.transpose(-1, -2)) * factor
    visible = triangular(*scores.shape[-2:]) if causal else None
    for mask in masks:
        if mask is None:
            continue
        mask = as_tensor(mask)
        require(_layout.broadcast(mask.shape, scores.shape) == scores.shape,
                "mask cannot expand the attention scores")
        if isinstance(mask, Mask):
            # SDPA uses true for visible positions. MultiheadAttention uses
            # true for blocked positions, including the key padding mask.
            keep = ~mask if block else mask
            visible = keep if visible is None else visible & keep
        else:
            scores = scores + mask
    probs = scores.softmax(-1) if visible is None else _masked_softmax(scores, visible)
    weights = dropout(probs, p)
    return weights @ value, weights


def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0,
                                 is_causal=False, *, scale=None, enable_gqa=False):
    """Attend over the penultimate axis. A True boolean mask entry is visible.

    Numeric masks are added to the scores. Fully hidden rows produce zeros.
    Supply dropout_p=0 for evaluation, even inside no_grad().
    """
    require(not (attn_mask is not None and is_causal), "choose an attention mask or causal mode")
    return attention(query, key, value, (attn_mask,), is_causal, dropout_p,
                     scale=scale, gqa=enable_gqa)[0]
