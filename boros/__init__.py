# SPDX-License-Identifier: Apache-2.0
"""Host interface to Boros' proof-enabled x86-64 Rattle programs."""

from . import autograd, nn, optim
from ._graph import enable_grad, is_grad_enabled, no_grad, set_grad_enabled
from .tensor import (
    Tensor, as_tensor, float64, from_numpy, full, manual_seed, matmul,
    ones, ones_like, rand, randn, tensor, zeros, zeros_like,
)
from ._version import __version__
from .data import Dataset
from .network import Sequential

load = Sequential.load
__all__ = [
    "Dataset", "Sequential", "Tensor", "__version__", "as_tensor", "autograd", "enable_grad", "float64",
    "from_numpy", "full", "is_grad_enabled", "load", "manual_seed", "matmul", "no_grad",
    "nn", "ones", "ones_like", "optim", "rand", "randn", "set_grad_enabled", "tensor", "zeros",
    "zeros_like",
]
