# SPDX-License-Identifier: Apache-2.0
"""Composable CPU modules. Subclasses implement forward with Boros tensors."""

from collections import namedtuple
import math

from boros_run.records import require
from ..data import integer, number
from ..tensor import Tensor, _random, _RNG, as_tensor, ones, randn, zeros
from . import functional as F

IncompatibleKeys = namedtuple("IncompatibleKeys", "missing_keys unexpected_keys")


class Parameter(Tensor):
    """A trainable leaf discovered by Module.parameters()."""

    __slots__ = ()

    def __init__(self, data, requires_grad=True):
        super().__init__(data, requires_grad=requires_grad)


class Module:
    """Assign Parameters or other Modules to attributes to register them."""

    def __init__(self):
        self.training = True
        self._buffers = {}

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
        require(isinstance(tensor, Tensor) and tensor.is_leaf and not tensor.requires_grad
                and not isinstance(tensor, Parameter), "buffers must be detached leaf tensors")
        self._buffers[name] = bool(persistent)
        setattr(self, name, tensor)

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
        shape = (normalized_shape,) if type(normalized_shape) is int else tuple(normalized_shape)
        require(len(shape) == 1, "LayerNorm supports the last axis")
        self.normalized_shape = (integer("normalized dimension", shape[0], 1, 4096),)
        self.eps = number("epsilon", eps, 0)
        require(self.eps > 0, "expected positive epsilon")
        self.weight = Parameter(ones(shape)) if elementwise_affine else None
        self.bias = Parameter(zeros(shape)) if elementwise_affine and bias else None

    def forward(self, input):
        return F.layer_norm(input, self.normalized_shape, self.weight, self.bias, self.eps)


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


class CrossEntropyLoss(_Loss):
    def __init__(self, reduction="mean", label_smoothing=0.0):
        super().__init__(reduction)
        self.label_smoothing = number("label smoothing", label_smoothing, 0, 1)

    def forward(self, input, target):
        return F.cross_entropy(input, target, self.reduction, label_smoothing=self.label_smoothing)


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
