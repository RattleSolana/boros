# SPDX-License-Identifier: Apache-2.0
"""Composable CPU modules. Subclasses implement forward with Boros tensors."""

from collections import namedtuple
import math

from boros_run.records import require
from ..data import integer, number
from ..tensor import Tensor, _options, _random, _RNG, as_tensor, ones, randn, zeros
from . import functional as F
from . import init as init
from . import utils as utils
from ._spatial import pad_input as _pad_input, pair as _pair, single as _single

IncompatibleKeys = namedtuple("IncompatibleKeys", "missing_keys unexpected_keys")


class Parameter(Tensor):
    """A trainable leaf discovered by Module.parameters()."""

    __slots__ = ()

    def __init__(self, data, requires_grad=True):
        super().__init__(data, requires_grad=requires_grad)


def _check_buffer(tensor):
    require(isinstance(tensor, Tensor) and tensor.is_leaf and not tensor.requires_grad
            and not isinstance(tensor, Parameter), "buffers must be detached leaf tensors")


class Module:
    """Assign Parameters or other Modules to attributes to register them."""

    def __init__(self):
        self.training = True
        self._buffers = {}

    def __setattr__(self, name, value):
        # Discovery walks attributes. Avoid silently dropping a registered
        # parameter or child when a computation returns a plain tensor.
        attributes = vars(self)
        previous = attributes.get(name)
        if value is not None:
            for kind in (Parameter, Module):
                if isinstance(previous, kind) and not isinstance(value, kind):
                    raise TypeError(f"{name} must be a {kind.__name__} or None")
        if name in attributes.get("_buffers", ()):
            _check_buffer(value)
        super().__setattr__(name, value)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError("implement forward() on your module")

    def named_children(self):
        for name, value in vars(self).items():
            if isinstance(value, Module):
                yield name, value

    def children(self):
        return (child for _, child in self.named_children())

    def named_modules(self):
        seen = set()
        todo = [("", self)]
        while todo:
            prefix, child = todo.pop()
            if id(child) in seen:
                continue
            seen.add(id(child))
            yield prefix, child
            todo.extend(((prefix + "." if prefix else "") + name, obj)
                        for name, obj in reversed(list(child.named_children())))

    def modules(self):
        return (module for _, module in self.named_modules())

    def apply(self, fn):
        """Call fn once per distinct module, children before parents, and return self."""
        require(callable(fn), "apply expects a callable")
        seen = set()
        stack = [(self, False)]
        while stack:
            module, ready = stack.pop()
            if ready:
                fn(module)
            elif id(module) not in seen:
                seen.add(id(module))
                stack.append((module, True))
                stack.extend((child, False) for child in reversed(list(module.children())))
        return self

    def named_parameters(self, recurse=True):
        """Stable traversal, with a single entry per shared Parameter."""
        seen = set()
        for prefix, module in self.named_modules():
            for name, value in vars(module).items():
                if isinstance(value, Parameter) and id(value) not in seen:
                    seen.add(id(value))
                    yield (prefix + "." if prefix else "") + name, value
            if not recurse:
                break

    def parameters(self, recurse=True):
        return (param for _, param in self.named_parameters(recurse))

    def register_buffer(self, name, tensor, persistent=True):
        require(isinstance(name, str) and name and "." not in name and not hasattr(self, name),
                "invalid or duplicate buffer name")
        _check_buffer(tensor)
        persistent = bool(persistent)
        setattr(self, name, tensor)
        self._buffers[name] = persistent

    def named_buffers(self, *, persistent_only=False):
        seen = set()
        for prefix, module in self.named_modules():
            for name, persistent in module._buffers.items():
                if persistent_only and not persistent:
                    continue
                value = getattr(module, name)
                if id(value) not in seen:
                    seen.add(id(value))
                    yield (prefix + "." if prefix else "") + name, value

    def buffers(self):
        return (buf for _, buf in self.named_buffers())

    def train(self, mode=True):
        require(type(mode) is bool, "expected a boolean training mode")
        for child in self.modules():
            child.training = mode
        return self

    def eval(self):
        return self.train(False)

    def zero_grad(self, set_to_none=True):
        _zero_grad(self.parameters(), set_to_none)

    def requires_grad_(self, requires_grad=True):
        for param in self.parameters():
            param.requires_grad_(requires_grad)
        return self

    def _members(self):
        yield from self.named_parameters()
        yield from self.named_buffers(persistent_only=True)

    def state_dict(self):
        """Detached snapshots, one per distinct parameter and persistent buffer."""
        return {key: value.detach() for key, value in self._members()}

    def _checked_state(self, state_dict, strict):
        members = dict(self._members())
        missing = [k for k in members if k not in state_dict]
        unexpected = [k for k in state_dict if k not in members]
        require(not strict or not (missing or unexpected),
                f"missing keys {missing}, unexpected keys {unexpected}")
        prepared = []
        for key, dest in members.items():
            if key in state_dict:
                value = as_tensor(state_dict[key])
                require(dest.is_leaf and value.shape == dest.shape, f"shape mismatch for {key}")
                prepared.append((dest, value._node.read()))
        return prepared, IncompatibleKeys(missing, unexpected)

    def load_state_dict(self, state_dict, strict=True):
        prepared, status = self._checked_state(state_dict, strict)
        for dest, raw in prepared:
            dest._replace(raw)
        return status

    def __repr__(self):
        children = list(self.named_children())
        if not children:
            return type(self).__name__ + "(" + self.extra_repr() + ")"
        lines = [f"({name}): {child!r}".replace("\n", "\n  ") for name, child in children]
        return type(self).__name__ + "(\n  " + "\n  ".join(lines) + "\n)"

    def extra_repr(self):
        return ""


def _zero_grad(parameters, set_to_none):
    for param in parameters:
        if param.grad is not None:
            param.grad = None if set_to_none else zeros(param.shape)


class ModuleList(Module):
    def __init__(self, modules=()):
        super().__init__()
        for module in modules:
            self.append(module)

    def append(self, module):
        require(isinstance(module, Module), "expected a Module")
        setattr(self, str(len(self)), module)
        return self

    def __len__(self):
        return sum(1 for _ in self.named_children())

    def __iter__(self):
        return self.children()

    def __getitem__(self, index):
        result = list(self.children())[index]
        if isinstance(index, slice):
            if isinstance(self, Sequential):
                return Sequential(*result)
            return ModuleList(result)
        return result


class Sequential(ModuleList):
    def __init__(self, *layers):
        super().__init__(layers)

    def forward(self, input):
        for layer in self:
            input = layer(input)
        return input


class Linear(Module):
    """Affine map with weight layout (out_features, in_features)."""

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = integer("input width", in_features, 1, 4096)
        self.out_features = integer("output width", out_features, 1, 4096)
        limit = 1.0 / math.sqrt(in_features)

        def draw():
            return _RNG.uniform(-limit, limit)

        self.weight = Parameter(_random((out_features, in_features), draw))
        self.bias = Parameter(_random((out_features,), draw)) if bias else None

    def forward(self, input):
        return F.linear(as_tensor(input), self.weight, self.bias)

    def extra_repr(self):
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bias={self.bias is not None}")


class LayerNorm(Module):
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True, bias=True):
        super().__init__()
        shape = self.normalized_shape = F._norm_shape(normalized_shape)
        self.eps = number("epsilon", eps, 0)
        require(self.eps > 0, "expected positive epsilon")
        self.weight = Parameter(ones(shape)) if elementwise_affine else None
        self.bias = Parameter(zeros(shape)) if elementwise_affine and bias else None

    def forward(self, input):
        return F.layer_norm(input, self.normalized_shape, self.weight, self.bias, self.eps)


class RMSNorm(Module):
    """Root mean square normalization over the last normalized_shape axes."""

    def __init__(self, normalized_shape, eps=None, elementwise_affine=True, device=None, dtype=None):
        super().__init__()
        _options(dtype, device)
        require(type(elementwise_affine) is bool, "expected boolean elementwise_affine")
        self.normalized_shape = F._norm_shape(normalized_shape)
        self.eps = None if eps is None else number("epsilon", eps, 0)
        self.elementwise_affine = elementwise_affine
        self.weight = Parameter(ones(self.normalized_shape)) if elementwise_affine else None

    def reset_parameters(self):
        if self.weight is not None:
            init.ones_(self.weight)

    def forward(self, input):
        return F.rms_norm(input, self.normalized_shape, self.weight, self.eps)

    def extra_repr(self):
        return f"{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"


class Identity(Module):
    def forward(self, input):
        return input


class ReLU(Module):
    forward = staticmethod(F.relu)


class Tanh(Module):
    forward = staticmethod(F.tanh)


class Sigmoid(Module):
    forward = staticmethod(F.sigmoid)


class SiLU(Module):
    forward = staticmethod(F.silu)


class GELU(Module):
    def __init__(self, approximate="tanh"):
        super().__init__()
        require(approximate == "tanh", "GELU currently supports the tanh approximation")
        self.approximate = approximate

    def forward(self, input):
        return F.gelu(input, approximate=self.approximate)


class Softmax(Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, input):
        return F.softmax(input, self.dim)


class LogSoftmax(Softmax):
    def forward(self, input):
        return F.log_softmax(input, self.dim)


class Dropout(Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = number("dropout probability", p, 0, 1)

    def forward(self, input):
        return F.dropout(input, self.p, self.training)


class Flatten(Module):
    def __init__(self, start_dim=1, end_dim=-1):
        super().__init__()
        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, input):
        return input.flatten(self.start_dim, self.end_dim)


class _Loss(Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        require(reduction in ("mean", "none", "sum"), "unknown reduction")
        self.reduction = reduction


class MSELoss(_Loss):
    def forward(self, input, target):
        return F.mse_loss(input, target, reduction=self.reduction)


class L1Loss(_Loss):
    def forward(self, input, target):
        return F.l1_loss(input, target, reduction=self.reduction)


class SmoothL1Loss(_Loss):
    def __init__(self, reduction="mean", beta=1.):
        super().__init__(reduction)
        self.beta = F._threshold("beta", beta)

    def forward(self, input, target):
        return F.smooth_l1_loss(input, target, reduction=self.reduction, beta=self.beta)


class HuberLoss(_Loss):
    def __init__(self, reduction="mean", delta=1.):
        super().__init__(reduction)
        self.delta = F._threshold("delta", delta)

    def forward(self, input, target):
        return F.huber_loss(input, target, reduction=self.reduction, delta=self.delta)


class NLLLoss(_Loss):
    def __init__(self, weight=None, *, ignore_index=-100, reduction="mean"):
        super().__init__(reduction)
        self.ignore_index = integer("ignore index", ignore_index, -(2**53), 2**53)
        if weight is None:
            self.weight = None
        else:
            self.register_buffer("weight", as_tensor(weight))

    def forward(self, input, target):
        return F.nll_loss(input, target, self.weight, reduction=self.reduction,
                          ignore_index=self.ignore_index)


class CrossEntropyLoss(NLLLoss):
    def __init__(self, weight=None, label_smoothing=0.0, *, ignore_index=-100, reduction="mean"):
        if isinstance(weight, str):
            reduction, weight = weight, None
        super().__init__(weight, ignore_index=ignore_index, reduction=reduction)
        self.label_smoothing = number("label smoothing", label_smoothing, 0, 1)

    def forward(self, input, target):
        return F.cross_entropy(input, target, self.weight, reduction=self.reduction,
                               ignore_index=self.ignore_index, label_smoothing=self.label_smoothing)


class BCEWithLogitsLoss(_Loss):
    def forward(self, input, target):
        return F.binary_cross_entropy_with_logits(input, target, self.reduction)


class Embedding(Module):
    """A trainable lookup table. Inputs are exact, detached class indices."""

    def __init__(self, num_embeddings, embedding_dim, padding_idx=None):
        super().__init__()
        self.num_embeddings = integer("embedding count", num_embeddings, 1, 4096)
        self.embedding_dim = integer("embedding dimension", embedding_dim, 1, 4096)
        values = randn(num_embeddings, embedding_dim)
        if padding_idx is not None:
            padding_idx = integer("padding index", padding_idx, -num_embeddings,
                                  num_embeddings-1) % num_embeddings
            start = 8 * padding_idx * embedding_dim
            raw = values._node.read()
            values = Tensor._leaf(values.shape, raw[:start] + bytes(8*embedding_dim)
                                  + raw[start+8*embedding_dim:])
        self.padding_idx = padding_idx
        self.weight = Parameter(values)

    def forward(self, input):
        return F.embedding(input, self.weight, self.padding_idx)

    def extra_repr(self):
        return f"{self.num_embeddings}, {self.embedding_dim}, padding_idx={self.padding_idx}"


class _Conv(Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 dilation, groups, bias, dimensions, padding_mode):
        super().__init__()
        require(type(bias) is bool, "bias must be boolean")
        require(padding_mode in ("zeros", "reflect", "replicate", "circular"),
                "unsupported padding mode")
        self.padding_mode = padding_mode
        self.in_channels = integer("input channels", in_channels, 1, 4096)
        self.out_channels = integer("output channels", out_channels, 1, 4096)
        self.groups = integer("groups", groups, 1, in_channels)
        require(in_channels % groups == out_channels % groups == 0,
                "groups must divide the input and output channel counts")
        self.kernel_size = dimensions(kernel_size, "kernel size")
        self.stride = dimensions(stride, "stride")
        self.dilation = dimensions(dilation, "dilation")
        if padding in ("valid", "same"):
            require(padding != "same" or all(s == 1 for s in self.stride),
                    "same padding requires stride one")
            self.padding = padding
        else:
            self.padding = dimensions(padding, "padding", low=0)
        shape = (out_channels, in_channels // groups, *self.kernel_size)
        size = integer("filter size", math.prod(shape[1:]), 1, 4096)
        limit = 1.0 / math.sqrt(size)

        def draw():
            return _RNG.uniform(-limit, limit)

        self.weight = Parameter(_random(shape, draw))
        self.bias = Parameter(_random((out_channels,), draw)) if bias else None

    def extra_repr(self):
        mode = "" if self.padding_mode == "zeros" else f", padding_mode={self.padding_mode!r}"
        return (f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
                f"stride={self.stride}, padding={self.padding}, dilation={self.dilation}, "
                f"groups={self.groups}, bias={self.bias is not None}{mode}")

    def forward(self, input):
        padding = self.padding
        if self.padding_mode != "zeros":
            input = _pad_input(input, padding, self.padding_mode, self.kernel_size, self.dilation)
            padding = 0
        fn = F.conv1d if len(self.kernel_size) == 1 else F.conv2d
        return fn(input, self.weight, self.bias, self.stride, padding, self.dilation, self.groups)


class Conv1d(_Conv):
    """NCL cross-correlation with (output, input per group, length) weights."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, bias=True, padding_mode="zeros", device=None, dtype=None):
        _options(dtype, device)
        super().__init__(in_channels, out_channels, kernel_size, stride, padding,
                         dilation, groups, bias, _single, padding_mode)


class Conv2d(_Conv):
    """NCHW cross-correlation with OIHW weights."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, bias=True, padding_mode="zeros", device=None, dtype=None):
        _options(dtype, device)
        super().__init__(in_channels, out_channels, kernel_size, stride, padding,
                         dilation, groups, bias, _pair, padding_mode)


class Unfold(Module):
    def __init__(self, kernel_size, dilation=1, padding=0, stride=1):
        super().__init__()
        self.kernel_size = _pair(kernel_size, "kernel size")
        self.dilation = _pair(dilation, "dilation")
        self.padding = _pair(padding, "padding", low=0)
        self.stride = _pair(stride, "stride")

    def forward(self, input):
        return F.unfold(input, self.kernel_size, self.dilation, self.padding, self.stride)


class Fold(Unfold):
    def __init__(self, output_size, kernel_size, dilation=1, padding=0, stride=1):
        super().__init__(kernel_size, dilation, padding, stride)
        self.output_size = _pair(output_size, "output size")

    def forward(self, input):
        return F.fold(input, self.output_size, self.kernel_size, self.dilation,
                      self.padding, self.stride)


class _Pool1d(Module):
    def __init__(self, kernel_size, stride, padding, ceil_mode):
        super().__init__()
        self.kernel_size = _single(kernel_size, "kernel size")
        self.stride = self.kernel_size if stride is None else _single(stride, "stride")
        self.padding = _single(padding, "padding", low=0)
        require(self.padding[0] <= self.kernel_size[0]//2, "pool padding exceeds half the kernel")
        require(type(ceil_mode) is bool, "ceil_mode must be boolean")
        self.ceil_mode = ceil_mode

    def extra_repr(self):
        fields = ("kernel_size", "stride", "padding", "dilation", "ceil_mode",
                  "return_indices", "count_include_pad")
        return ", ".join(f"{k}={getattr(self, k)}" for k in fields if hasattr(self, k))


class MaxPool1d(_Pool1d):
    def __init__(self, kernel_size, stride=None, padding=0, dilation=1,
                 return_indices=False, ceil_mode=False):
        super().__init__(kernel_size, stride, padding, ceil_mode)
        self.dilation = _single(dilation, "dilation")
        require(type(return_indices) is bool, "return_indices must be boolean")
        self.return_indices = return_indices

    def forward(self, input):
        return F.max_pool1d(input, self.kernel_size, self.stride, self.padding,
                            self.dilation, self.ceil_mode, self.return_indices)


class AvgPool1d(_Pool1d):
    def __init__(self, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True):
        super().__init__(kernel_size, stride, padding, ceil_mode)
        require(type(count_include_pad) is bool, "count_include_pad must be boolean")
        self.count_include_pad = count_include_pad

    def forward(self, input):
        return F.avg_pool1d(input, self.kernel_size, self.stride, self.padding,
                            self.ceil_mode, self.count_include_pad)


class AdaptiveAvgPool1d(Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = _single(output_size, "output size")

    def extra_repr(self):
        return f"output_size={self.output_size}"

    def forward(self, input):
        return F.adaptive_avg_pool1d(input, self.output_size)


class MaxPool2d(Module):
    def __init__(self, kernel_size, stride=None, padding=0, dilation=1,
                 return_indices=False, ceil_mode=False):
        super().__init__()
        self.kernel_size = _pair(kernel_size, "kernel size")
        self.stride = self.kernel_size if stride is None else _pair(stride, "stride")
        self.padding = _pair(padding, "padding", low=0)
        self.dilation = _pair(dilation, "dilation")
        self.return_indices = bool(return_indices)
        self.ceil_mode = bool(ceil_mode)

    def forward(self, input):
        return F.max_pool2d(input, self.kernel_size, self.stride, self.padding,
                            self.dilation, self.ceil_mode, self.return_indices)


class AvgPool2d(Module):
    def __init__(self, kernel_size, stride=None, padding=0, ceil_mode=False,
                 count_include_pad=True, divisor_override=None):
        super().__init__()
        self.kernel_size = _pair(kernel_size, "kernel size")
        self.stride = self.kernel_size if stride is None else _pair(stride, "stride")
        self.padding = _pair(padding, "padding", low=0)
        self.ceil_mode = bool(ceil_mode)
        self.count_include_pad = bool(count_include_pad)
        self.divisor_override = divisor_override

    def forward(self, input):
        return F.avg_pool2d(input, self.kernel_size, self.stride, self.padding,
                            self.ceil_mode, self.count_include_pad, self.divisor_override)


class AdaptiveAvgPool2d(Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, input):
        return F.adaptive_avg_pool2d(input, self.output_size)


class _BatchNorm(Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True,
                 track_running_stats=True, *, bias=True):
        super().__init__()
        n = self.num_features = integer("number of features", num_features, 1, 4096)
        self.eps = number("epsilon", eps, 0)
        require(self.eps > 0, "expected positive epsilon")
        self.momentum = None if momentum is None else number("momentum", momentum, 0, 1)
        self.affine = bool(affine)
        self.track_running_stats = bool(track_running_stats)
        self.weight = Parameter(ones(n)) if affine else None
        self.bias = Parameter(zeros(n)) if affine and bias else None
        if self.track_running_stats:
            self.register_buffer("running_mean", zeros(n))
            self.register_buffer("running_var", ones(n))
            self.register_buffer("num_batches_tracked", Tensor(0))
        else:
            self.running_mean = self.running_var = self.num_batches_tracked = None

    def reset_running_stats(self):
        if self.track_running_stats:
            self.running_mean.copy_(zeros(self.num_features))
            self.running_var.copy_(ones(self.num_features))
            self.num_batches_tracked.copy_(0)

    def forward(self, input):
        require(input.ndim in self._ranks and input.shape[1] == self.num_features,
                "unexpected batch normalization input shape")
        update = self.training and self.track_running_stats
        factor = self.momentum or 0.0
        if update:
            count = self.num_batches_tracked.item()
            require(count.is_integer() and 0 <= count < 2**53, "invalid batch count")
            next_count = Tensor(count + 1)
            if self.momentum is None:
                factor = 1 / (count + 1)
        out = F.batch_norm(input, self.running_mean, self.running_var, self.weight,
                           self.bias, self.training or not self.track_running_stats,
                           factor, self.eps)
        if update:
            self.num_batches_tracked.copy_(next_count)
        return out

    def extra_repr(self):
        return (f"{self.num_features}, eps={self.eps}, momentum={self.momentum}, "
                f"affine={self.affine}, track_running_stats={self.track_running_stats}")


class BatchNorm1d(_BatchNorm):
    _ranks = (2, 3)


class BatchNorm2d(_BatchNorm):
    _ranks = (4,)


class GroupNorm(Module):
    def __init__(self, num_groups, num_channels, eps=1e-5, affine=True, *, bias=True):
        super().__init__()
        self.num_channels = integer("channels", num_channels, 1, 4096)
        self.num_groups = integer("groups", num_groups, 1, num_channels)
        require(num_channels % num_groups == 0, "channels must be divisible by groups")
        self.eps = number("epsilon", eps, 0)
        require(self.eps > 0, "expected positive epsilon")
        self.affine = bool(affine)
        self.weight = Parameter(ones(num_channels)) if affine else None
        self.bias = Parameter(zeros(num_channels)) if affine and bias else None

    def forward(self, input):
        require(input.ndim >= 2 and input.shape[1] == self.num_channels, "unexpected channel count")
        return F.group_norm(input, self.num_groups, self.weight, self.bias, self.eps)


# These blocks compose the modules above.
from ._transformer import (
    MultiheadAttention as MultiheadAttention,
    Transformer as Transformer,
    TransformerDecoder as TransformerDecoder,
    TransformerDecoderLayer as TransformerDecoderLayer,
    TransformerEncoder as TransformerEncoder,
    TransformerEncoderLayer as TransformerEncoderLayer,
)
from ._recurrent import (
    GRU as GRU,
    GRUCell as GRUCell,
    LSTM as LSTM,
    LSTMCell as LSTMCell,
    RNN as RNN,
    RNNCell as RNNCell,
)
