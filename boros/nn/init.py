# SPDX-License-Identifier: Apache-2.0
"""Initialize existing numeric leaves without recording a gradient edge."""

from array import array
from io import BytesIO
import math
from numbers import Real
from random import Random
import struct

from boros_run.records import require
from .._graph import no_grad
from ..data import LIMIT, integer, number
from ..tensor import Tensor, _RNG

__all__ = [
    "calculate_gain", "constant_", "ones_", "zeros_", "uniform_", "normal_",
    "eye_", "dirac_", "xavier_uniform_", "xavier_normal_", "kaiming_uniform_", "kaiming_normal_",
]


def _leaf(tensor):
    require(isinstance(tensor, Tensor) and tensor.is_leaf, "expected a numeric leaf tensor")


def _scalar(name, value, low=-LIMIT):
    require(isinstance(value, Real), f"expected numeric {name}")
    return number(name, value, low)


def calculate_gain(nonlinearity, param=None):
    """Return the gain for an activation. For leaky ReLU, param is its negative slope."""
    require(type(nonlinearity) is str, "expected an activation name")
    if param is not None:
        param = _scalar("negative slope", param)
    if nonlinearity in ("linear", "sigmoid", "conv1d", "conv2d", "conv3d",
                        "conv_transpose1d", "conv_transpose2d", "conv_transpose3d"):
        return 1.0
    if nonlinearity == "tanh":
        return 5.0 / 3
    if nonlinearity == "relu":
        return math.sqrt(2.0)
    if nonlinearity == "leaky_relu":
        slope = .01 if param is None else param
        return math.sqrt(2.0 / (1 + slope*slope))
    if nonlinearity == "selu":
        return .75
    raise ValueError(f"unsupported nonlinearity {nonlinearity!r}")


@no_grad()
def constant_(tensor, val):
    """Fill tensor with val and return the same leaf."""
    _leaf(tensor)
    value = _scalar("fill value", val)
    tensor._replace(struct.pack("<d", value) * tensor.numel())
    return tensor


def zeros_(tensor):
    """Fill tensor with zeros."""
    return constant_(tensor, 0.0)


def ones_(tensor):
    """Fill tensor with ones."""
    return constant_(tensor, 1.0)


@no_grad()
def _sample(tensor, generator, first, second, *, normal):
    _leaf(tensor)
    rng = _RNG if generator is None else generator
    require(type(rng) is Random, "expected a random.Random generator or None")
    draw = rng.gauss if normal else rng.uniform
    state = rng.getstate()
    # Keep only a small block of doubles beside the final byte string. No
    # leaf changes until every draw passes the same bounds as tensor().
    raw = BytesIO()
    remaining = tensor.numel()
    try:
        while remaining:
            count = min(remaining, 8192)
            values = array("d", (draw(first, second) for _ in range(count)))
            require(all(-LIMIT <= v <= LIMIT for v in values), "initial value outside tensor bounds")
            raw.write(values)
            remaining -= count
        tensor._replace(raw.getvalue())
    except BaseException:
        # Restore the Gaussian cache as well as the underlying uniform stream.
        rng.setstate(state)
        raise
    return tensor


def uniform_(tensor, a=0.0, b=1.0, generator=None):
    """Draw uniformly from [a, b] using the Boros host generator by default."""
    a = _scalar("lower bound", a)
    b = _scalar("upper bound", b)
    require(a <= b, "lower bound exceeds upper bound")
    return _sample(tensor, generator, a, b, normal=False)


def normal_(tensor, mean=0.0, std=1.0, generator=None):
    """Draw from a normal distribution with the given mean and standard deviation."""
    return _sample(tensor, generator, _scalar("mean", mean), _scalar("std", std, 0), normal=True)


@no_grad()
def _identity(tensor, groups):
    outputs, inputs, *kernel = tensor.shape
    per_group = outputs // groups
    width = math.prod(kernel)
    center = 0
    for size in kernel:
        center = center * size + size // 2
    # Extending a BytesIO zero-fills the gaps. Only the diagonal entries
    # need individual writes, even for a large rectangular matrix.
    raw = BytesIO()
    raw.seek(8 * tensor.numel() - 1)
    raw.write(b"\0")
    one = struct.pack("<d", 1.0)
    for group in range(groups):
        for channel in range(min(per_group, inputs)):
            row = group * per_group + channel
            index = (row * inputs + channel) * width + center
            raw.seek(8 * index)
            raw.write(one)
    tensor._replace(raw.getvalue())
    return tensor


def eye_(tensor):
    """Fill a rectangular matrix with ones on the main diagonal and zeros elsewhere."""
    _leaf(tensor)
    require(tensor.ndim == 2, "eye_ expects a matrix")
    return _identity(tensor, 1)


def dirac_(tensor, groups=1):
    """Set each convolution group's central taps to a rectangular identity."""
    _leaf(tensor)
    require(tensor.ndim in (3, 4, 5), "dirac_ expects a rank 3, 4 or 5 convolution weight")
    groups = integer("groups", groups, 1, tensor.shape[0])
    require(tensor.shape[0] % groups == 0, "groups must divide the output channels")
    return _identity(tensor, groups)


def _fans(tensor):
    _leaf(tensor)
    require(tensor.ndim >= 2, "fan calculation needs at least two dimensions")
    outputs, inputs, *kernel = tensor.shape
    width = math.prod(kernel)
    return inputs * width, outputs * width


def _xavier_std(tensor, gain):
    fan_in, fan_out = _fans(tensor)
    return _scalar("gain", gain, 0) * math.sqrt(2.0 / (fan_in + fan_out))


def xavier_uniform_(tensor, gain=1.0, generator=None):
    """Apply Xavier uniform initialization to a matrix or filter bank."""
    bound = math.sqrt(3.0) * _xavier_std(tensor, gain)
    return uniform_(tensor, -bound, bound, generator)


def xavier_normal_(tensor, gain=1.0, generator=None):
    """Apply Xavier normal initialization to a matrix or filter bank."""
    return normal_(tensor, 0.0, _xavier_std(tensor, gain), generator)


def _kaiming_std(tensor, a, mode, nonlinearity):
    fan_in, fan_out = _fans(tensor)
    require(type(mode) is str and mode.lower() in ("fan_in", "fan_out"),
            "expected fan_in or fan_out")
    fan = fan_in if mode.lower() == "fan_in" else fan_out
    return calculate_gain(nonlinearity, a) / math.sqrt(fan)


def kaiming_uniform_(tensor, a=0, mode="fan_in", nonlinearity="leaky_relu", generator=None):
    """Apply Kaiming uniform initialization, assuming weights shaped (out, in, ...)."""
    bound = math.sqrt(3.0) * _kaiming_std(tensor, a, mode, nonlinearity)
    return uniform_(tensor, -bound, bound, generator)


def kaiming_normal_(tensor, a=0, mode="fan_in", nonlinearity="leaky_relu", generator=None):
    """Apply Kaiming normal initialization, assuming weights shaped (out, in, ...)."""
    return normal_(tensor, 0.0, _kaiming_std(tensor, a, mode, nonlinearity), generator)
