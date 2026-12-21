# SPDX-License-Identifier: Apache-2.0
"""Multi-head attention and transformer blocks using the checked CPU graph."""

from copy import deepcopy
import math

from boros_run.records import require
from .._mask import Mask, triangular
from ..data import integer, number
from ..tensor import Tensor, _options, _random, _RNG, as_tensor, cat, zeros
from . import Dropout, LayerNorm, Linear, Module, ModuleList, Parameter
from . import functional as F
from ._attention import attention


def _projector(rows, cols):
    limit = math.sqrt(6.0 / (rows+cols))
    return Parameter(_random((rows, cols), lambda: _RNG.uniform(-limit, limit)))


def _pad(mask, extra):
    if not extra or mask is None:
        return mask
    if isinstance(mask, Mask):
        if mask._flags is not None:
            return Mask._live(cat((mask._tensor(), zeros((*mask.shape[:-1], extra))), -1))
        n = mask.shape[-1]
        data = b"".join(mask._bits[i:i+n] + bytes(extra) for i in range(0, mask.numel(), n))
        return Mask._make((*mask.shape[:-1], n+extra), data)
    return cat((mask, zeros((*mask.shape[:-1], extra))), dim=-1)


def _masks(weights, padding, causal, batch, heads, length, source, single, extra):
    if weights is not None:
        weights = as_tensor(weights)
        if weights.ndim == 3:
            require(weights.shape == (batch*heads, length, source),
                    "expected one attention mask per batch and head")
            weights = weights.reshape(batch, heads, length, source)
        else:
            require(weights.shape == (length, source), "invalid attention mask shape")
    if padding is not None:
        padding = as_tensor(padding)
        require(padding.shape == ((source,) if single else (batch, source)),
                "invalid key padding mask shape")
        padding = padding.reshape(batch, 1, 1, source)
    future = ~triangular(length, source) if causal else None
    return tuple(_pad(item, extra) for item in (weights, padding, future))


class MultiheadAttention(Module):
    """Self or cross attention. True mask entries block attention."""

    def __init__(self, embed_dim, num_heads, dropout=0.0, bias=True, add_bias_kv=False,
                 add_zero_attn=False, kdim=None, vdim=None, batch_first=False,
                 device=None, dtype=None):
        super().__init__()
        _options(dtype, device)
        e = self.embed_dim = integer("embedding dimension", embed_dim, 1, 4096//3)
        self.num_heads = integer("number of heads", num_heads, 1, e)
        require(e % num_heads == 0, "embedding dimension must be divisible by the head count")
        self.head_dim = e // num_heads
        self.dropout = number("attention dropout", dropout, 0, 1)
        self.batch_first = bool(batch_first)
        self.add_zero_attn = bool(add_zero_attn)
        self.kdim = e if kdim is None else integer("key dimension", kdim, 1, 4096)
        self.vdim = e if vdim is None else integer("value dimension", vdim, 1, 4096)
        if self.kdim == self.vdim == e:
            self.in_proj_weight = _projector(3*e, e)
            self.q_proj_weight = self.k_proj_weight = self.v_proj_weight = None
        else:
            self.in_proj_weight = None
            self.q_proj_weight = _projector(e, e)
            self.k_proj_weight = _projector(e, self.kdim)
            self.v_proj_weight = _projector(e, self.vdim)
        self.in_proj_bias = Parameter(zeros(3*e)) if bias else None
        if add_bias_kv:
            def draw():
                return _RNG.gauss(0, 1/math.sqrt(e))

            self.bias_k = Parameter(_random((1, 1, e), draw))
            self.bias_v = Parameter(_random((1, 1, e), draw))
        else:
            self.bias_k = self.bias_v = None
        self.out_proj = Linear(e, e, bias=bias)
        if bias:
            self.out_proj.bias = Parameter(zeros(e))

    def _project(self, query, key, value):
        e = self.embed_dim
        if query is key is value and self.in_proj_weight is not None:
            qkv = F.linear(query, self.in_proj_weight, self.in_proj_bias)
            return qkv[..., :e], qkv[..., e:2*e], qkv[..., 2*e:]
        weights = (self.q_proj_weight, self.k_proj_weight, self.v_proj_weight)
        result = []
        for i, x in enumerate((query, key, value)):
            rows = slice(i*e, (i+1)*e)
            w = weights[i] if self.in_proj_weight is None else self.in_proj_weight[rows]
            bias = None if self.in_proj_bias is None else self.in_proj_bias[rows]
            result.append(F.linear(x, w, bias))
        return result

    def forward(self, query, key, value, key_padding_mask=None, need_weights=True,
                attn_mask=None, average_attn_weights=True, is_causal=False):
        require(all(isinstance(x, Tensor) and x.ndim == query.ndim for x in (query, key, value))
                and query.ndim in (2, 3), "expected three sequences of equal rank")
        single = query.ndim == 2
        require(query.shape[-1] == self.embed_dim and key.shape[-1] == self.kdim
                and value.shape[-1] == self.vdim, "unexpected attention feature width")
        q, k, v = self._project(query, key, value)
        if single:
            q, k, v = (x.unsqueeze(0) for x in (q, k, v))
        elif not self.batch_first:
            q, k, v = (x.transpose(0, 1) for x in (q, k, v))
        batch, length, e = q.shape
        source = k.shape[1]
        require(k.shape == v.shape == (batch, source, e), "inconsistent batch or source length")
        extra = int(self.bias_k is not None) + int(self.add_zero_attn)
        masks = _masks(attn_mask, key_padding_mask, is_causal, batch, self.num_heads,
                       length, source, single, extra)
        if self.bias_k is not None:
            k = cat([k, self.bias_k.expand(batch, 1, e)], dim=1)
            v = cat([v, self.bias_v.expand(batch, 1, e)], dim=1)
        if self.add_zero_attn:
            blank = zeros(batch, 1, e)
            k = cat([k, blank], dim=1)
            v = cat([v, blank], dim=1)

        def heads(x):
            return x.reshape(batch, x.shape[1], self.num_heads, self.head_dim).transpose(1, 2)

        context, weights = attention(heads(q), heads(k), heads(v), masks, False,
                                     self.dropout if self.training else 0., block=True)
        output = self.out_proj(context.transpose(1, 2).reshape(batch, length, e))
        if not need_weights:
            weights = None
        elif average_attn_weights:
            weights = weights.mean(1)
        if single:
            output = output.squeeze(0)
            if weights is not None:
                weights = weights.squeeze(0)
        elif not self.batch_first:
            output = output.transpose(0, 1)
        return output, weights


class _Block(Module):
    _decoder = False

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu",
                 layer_norm_eps=1e-5, batch_first=False, norm_first=False, bias=True,
                 device=None, dtype=None):
        super().__init__()
        _options(dtype, device)
        self.self_attn = MultiheadAttention(d_model, nhead, dropout, bias, batch_first=batch_first)
        if self._decoder:
            self.multihead_attn = MultiheadAttention(d_model, nhead, dropout, bias,
                                                     batch_first=batch_first)
        self.linear1 = Linear(d_model, dim_feedforward, bias=bias)
        self.dropout = Dropout(dropout)
        self.linear2 = Linear(dim_feedforward, d_model, bias=bias)
        self.norm_first = bool(norm_first)
        self.norm1 = LayerNorm(d_model, eps=layer_norm_eps, bias=bias)
        self.norm2 = LayerNorm(d_model, eps=layer_norm_eps, bias=bias)
        if self._decoder:
            self.norm3 = LayerNorm(d_model, eps=layer_norm_eps, bias=bias)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)
        if self._decoder:
            self.dropout3 = Dropout(dropout)
        if isinstance(activation, str):
            require(activation == "relu", "use relu or a callable such as GELU(approximate='tanh')")
            activation = F.relu
        require(callable(activation), "expected an activation function")
        self.activation = activation
        self.activation_name = getattr(activation, "__name__", type(activation).__name__)

    def _self(self, x, mask, padding, causal):
        a = self.norm1(x) if self.norm_first else x
        value, _ = self.self_attn(a, a, a, attn_mask=mask, key_padding_mask=padding,
                                  need_weights=False, is_causal=causal)
        x = x + self.dropout1(value)
        return x if self.norm_first else self.norm1(x)

    def _feed(self, x, norm, dropout):
        a = norm(x) if self.norm_first else x
        value = self.linear2(self.dropout(self.activation(self.linear1(a))))
        x = x + dropout(value)
        return x if self.norm_first else norm(x)


class TransformerEncoderLayer(_Block):
    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        x = self._self(src, src_mask, src_key_padding_mask, is_causal)
        return self._feed(x, self.norm2, self.dropout2)


class TransformerDecoderLayer(_Block):
    _decoder = True

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None,
                memory_key_padding_mask=None, tgt_is_causal=False, memory_is_causal=False):
        x = self._self(tgt, tgt_mask, tgt_key_padding_mask, tgt_is_causal)
        q = self.norm2(x) if self.norm_first else x
        value, _ = self.multihead_attn(q, memory, memory, attn_mask=memory_mask,
                                       key_padding_mask=memory_key_padding_mask,
                                       need_weights=False, is_causal=memory_is_causal)
        x = x + self.dropout2(value)
        if not self.norm_first:
            x = self.norm2(x)
        return self._feed(x, self.norm3, self.dropout3)


class _Stack(Module):
    def __init__(self, layer, num_layers, norm):
        super().__init__()
        require(isinstance(layer, Module) and (norm is None or isinstance(norm, Module)),
                "expected a layer and optional normalization module")
        self.num_layers = integer("layer count", num_layers, 1, 4096)
        self.layers = ModuleList(deepcopy(layer) for _ in range(num_layers))
        self.norm = norm

    def _final(self, x):
        return x if self.norm is None else self.norm(x)


class TransformerEncoder(_Stack):
    def __init__(self, encoder_layer, num_layers, norm=None, enable_nested_tensor=False,
                 mask_check=True):
        require(not enable_nested_tensor, "nested tensors are unsupported")
        require(mask_check, "disabling mask checks is unsupported")
        super().__init__(encoder_layer, num_layers, norm)

    def forward(self, src, mask=None, src_key_padding_mask=None, is_causal=None):
        x = src
        for layer in self.layers:
            x = layer(x, src_mask=mask, src_key_padding_mask=src_key_padding_mask,
                      is_causal=bool(is_causal))
        return self._final(x)


class TransformerDecoder(_Stack):
    def __init__(self, decoder_layer, num_layers, norm=None):
        super().__init__(decoder_layer, num_layers, norm)

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None,
                memory_key_padding_mask=None, tgt_is_causal=None, memory_is_causal=False):
        x = tgt
        for layer in self.layers:
            x = layer(x, memory, tgt_mask=tgt_mask, memory_mask=memory_mask,
                      tgt_key_padding_mask=tgt_key_padding_mask,
                      memory_key_padding_mask=memory_key_padding_mask,
                      tgt_is_causal=bool(tgt_is_causal), memory_is_causal=memory_is_causal)
        return self._final(x)


class Transformer(Module):
    """An encoder and decoder. Supply embedded sequences with positional information."""

    def __init__(self, d_model=512, nhead=8, num_encoder_layers=6, num_decoder_layers=6,
                 dim_feedforward=2048, dropout=0.1, activation="relu", custom_encoder=None,
                 custom_decoder=None, layer_norm_eps=1e-5, batch_first=False, norm_first=False,
                 bias=True, device=None, dtype=None):
        super().__init__()
        _options(dtype, device)
        self.d_model = integer("model width", d_model, 1, 4096//3)
        self.nhead = integer("number of heads", nhead, 1, d_model)
        self.batch_first = bool(batch_first)
        args = (d_model, nhead, dim_feedforward, dropout, activation,
                layer_norm_eps, batch_first, norm_first, bias)
        if custom_encoder is None:
            self.encoder = TransformerEncoder(TransformerEncoderLayer(*args), num_encoder_layers,
                                              LayerNorm(d_model, eps=layer_norm_eps, bias=bias))
        else:
            require(isinstance(custom_encoder, Module), "expected an encoder")
            self.encoder = custom_encoder
        if custom_decoder is None:
            self.decoder = TransformerDecoder(TransformerDecoderLayer(*args), num_decoder_layers,
                                              LayerNorm(d_model, eps=layer_norm_eps, bias=bias))
        else:
            require(isinstance(custom_decoder, Module), "expected a decoder")
            self.decoder = custom_decoder
        # A standalone stack clones its template. The full model initializes
        # each matrix independently, including matrices in repeated layers.
        for p in self.parameters():
            if p.ndim == 2:
                p._replace(_projector(*p.shape)._node.read())

    @staticmethod
    def generate_square_subsequent_mask(sz, device=None, dtype=None):
        """Boolean block mask. Positions above the diagonal are hidden."""
        require(device in (None, "cpu") and dtype in (None, "bool", bool),
                "causal masks are boolean CPU values")
        return ~triangular(sz, sz)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None, memory_mask=None,
                src_key_padding_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None,
                src_is_causal=None, tgt_is_causal=None, memory_is_causal=False):
        require(src.ndim == tgt.ndim and src.ndim in (2, 3), "expected sequences of equal rank")
        require(src.shape[-1] == tgt.shape[-1] == self.d_model, "unexpected model width")
        if src.ndim == 3:
            axis = 0 if self.batch_first else 1
            require(src.shape[axis] == tgt.shape[axis], "batch sizes must match")
        memory = self.encoder(src, mask=src_mask, src_key_padding_mask=src_key_padding_mask,
                              is_causal=src_is_causal)
        return self.decoder(tgt, memory, tgt_mask=tgt_mask, memory_mask=memory_mask,
                            tgt_key_padding_mask=tgt_key_padding_mask,
                            memory_key_padding_mask=memory_key_padding_mask,
                            tgt_is_causal=tgt_is_causal, memory_is_causal=memory_is_causal)
