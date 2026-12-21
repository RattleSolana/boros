# SPDX-License-Identifier: Apache-2.0
"""Host interface to Boros' proof-enabled x86-64 Rattle programs."""

from . import autograd, nn, optim, safetensors, utils
from ._reductions import amax, amin, argmin, logsumexp, min, std, std_mean, var_mean
from ._session import get_num_threads, session
from .graph_run import GraphRun
from .checkpoints import load_checkpoint, save_checkpoint
from ._mask import Mask, boolean as bool
from ._graph import enable_grad, is_grad_enabled, no_grad, set_grad_enabled
from .tensor import (
    Tensor, arange, as_tensor, bmm, cat, float64, from_numpy, full, manual_seed, matmul,
    ones, ones_like, rand, randn, stack, tensor, where, zeros, zeros_like,
)
from ._version import __version__
from .data import Dataset
from .network import Sequential

load = Sequential.load
__all__ = [
    "amax", "amin", "argmin", "logsumexp", "min", "std", "std_mean", "var_mean",
    "GraphRun", "Mask", "bool", "Dataset", "Sequential", "Tensor", "__version__", "arange", "as_tensor", "autograd", "bmm", "cat", "enable_grad", "float64",
    "from_numpy", "full", "get_num_threads", "is_grad_enabled", "load", "load_checkpoint", "manual_seed", "matmul", "no_grad",
    "nn", "ones", "ones_like", "optim", "rand", "randn", "safetensors", "save_checkpoint", "session",
    "set_grad_enabled", "stack", "tensor", "utils", "where", "zeros", "zeros_like",
]
