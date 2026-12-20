# SPDX-License-Identifier: Apache-2.0
"""Immutable optimizer settings. Rattle owns and updates the numerical state."""

from dataclasses import dataclass
import struct

from boros_run.records import fields, require, unhex
from .data import number


def _bounded(x, name, high=2.0**200):
    return number(name, x, 0, high)


def _coefficient(x, name):
    value = _bounded(x, name, 1)
    require(value < 1.0, f"{name} must be below 1")
    return value


@dataclass(frozen=True, slots=True)
class SGD:
    """Mini-batch SGD, optionally with a persistent momentum buffer."""

    lr: float = 0.01
    momentum: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "lr", _bounded(self.lr, "learning rate"))
        object.__setattr__(self, "momentum", _coefficient(self.momentum, "momentum"))

    @property
    def slots(self):
        return int(self.momentum != 0)


@dataclass(frozen=True, slots=True)
class Adam:
    """Adam with bias correction and epsilon outside the square root."""

    lr: float = 0.001
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8

    def __post_init__(self):
        require(type(self.betas) in (list, tuple) and len(self.betas) == 2, "expected two betas")
        betas = tuple(_coefficient(x, "beta") for x in self.betas)
        eps = _bounded(self.eps, "epsilon")
        require(eps > 0, "epsilon must be positive")
        object.__setattr__(self, "lr", _bounded(self.lr, "learning rate"))
        object.__setattr__(self, "betas", betas)
        object.__setattr__(self, "eps", eps)

    @property
    def slots(self):
        return 2


@dataclass(frozen=True, slots=True)
class AdamW(Adam):
    """Adam with decoupled weight decay on all parameters, including biases."""

    weight_decay: float = 0.01

    def __post_init__(self):
        Adam.__post_init__(self)
        object.__setattr__(self, "weight_decay", _bounded(self.weight_decay, "weight decay"))


def _wire(x):
    return struct.pack("<d", x).hex()


def _float(x):
    return struct.unpack("<d", unhex(x, 8))[0]


def describe(optimizer):
    config = {"name": type(optimizer).__name__, "lr": _wire(optimizer.lr)}
    if type(optimizer) is SGD:
        return dict(config, momentum=_wire(optimizer.momentum))
    config.update(betas=list(map(_wire, optimizer.betas)), eps=_wire(optimizer.eps))
    if type(optimizer) is AdamW:
        config["weight_decay"] = _wire(optimizer.weight_decay)
    return config


def restore(config):
    require(type(config) is dict, "invalid optimizer record")
    name = config.get("name")
    if name == "SGD":
        fields(config, "name", "lr", "momentum")
        return SGD(_float(config["lr"]), _float(config["momentum"]))
    require(name in ("Adam", "AdamW"), "unknown optimizer")
    extra = ("weight_decay",) if name == "AdamW" else ()
    fields(config, "name", "lr", "betas", "eps", *extra)
    require(type(config["betas"]) is list and len(config["betas"]) == 2, "expected two betas")
    args = _float(config["lr"]), tuple(map(_float, config["betas"])), _float(config["eps"])
    if name == "AdamW":
        return AdamW(*args, weight_decay=_float(config["weight_decay"]))
    return Adam(*args)


def coefficients(optimizer, completed):
    """Emit per-update binary64 divisors using the same order after a restart."""
    if type(optimizer) is SGD:
        entry = (optimizer.momentum, 0.0, 1e-8, 0.0, 1.0, 1.0)
        while True:
            yield entry
    first, second = optimizer.betas
    decay = optimizer.weight_decay if type(optimizer) is AdamW else 0.0
    a = b = 1.0
    for _ in range(completed):
        a *= first
        b *= second
    while True:
        a *= first
        b *= second
        yield first, second, optimizer.eps, decay, 1.0 - a, 1.0 - b
