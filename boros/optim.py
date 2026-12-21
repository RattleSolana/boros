# SPDX-License-Identifier: Apache-2.0
"""Optimizer settings for fit() and checked steps for arbitrary leaf tensors."""

from collections.abc import Iterable, Mapping, Set
from dataclasses import asdict, dataclass
from itertools import islice
import struct
import sys

from boros_run.records import fields, require, unhex
from . import lr_scheduler
from ._graph import MAX_NODES, enable_grad, invoke, matrix
from .data import MAX_UPDATES, integer, number
from .tensor import Tensor

# Keep optim.py importable as a module while supporting the dotted import
# from boros.optim.lr_scheduler import StepLR.
sys.modules[__name__ + ".lr_scheduler"] = lr_scheduler


def _bounded(x, name, high=2.0**200):
    return number(name, x, 0, high)


def _coefficient(x, name):
    value = _bounded(x, name, 1)
    require(value < 1.0, f"{name} must be below 1")
    return value


class _Bind(type):
    """Keep the immutable fit() settings and support SGD(model.parameters(), ...)."""

    def __call__(cls, *args, **kwargs):
        if "params" in kwargs:
            params = kwargs.pop("params")
        elif args and isinstance(args[0], Iterable) and not isinstance(args[0], (str, bytes)):
            params, *args = args
        else:
            return super().__call__(*args, **kwargs)
        return Optimizer(params, super().__call__(*args, **kwargs))


class _Settings(metaclass=_Bind):
    __slots__ = ()

    def bind(self, parameters):
        return Optimizer(parameters, self)


@dataclass(frozen=True, slots=True)
class SGD(_Settings):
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
class Adam(_Settings):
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

@dataclass(frozen=True, slots=True)
class _State:
    count: int = 0
    buffers: tuple[bytes, ...] = ()
    powers: tuple[float, float] = (1.0, 1.0)


def _names(config):
    if config.slots == 0:
        return ()
    if config.slots == 1:
        return ("momentum_buffer",)
    return ("exp_avg", "exp_avg_sq")


def _advance(config, state):
    if isinstance(config, SGD):
        return state.powers, (config.momentum, 0.0, 1e-8, 0.0, 1.0, 1.0)
    first, second = config.betas
    a, b = state.powers
    powers = a * first, b * second
    decay = config.weight_decay if isinstance(config, AdamW) else 0.0
    return powers, (first, second, config.eps, decay, 1.0-powers[0], 1.0-powers[1])


def _parameters(values, limit=MAX_NODES):
    require(isinstance(values, Iterable) and not isinstance(values, (Tensor, Mapping, Set, str, bytes)),
            "expected an ordered iterable of optimizer parameters")
    items = tuple(islice(values, limit + 1))
    require(0 < len(items) <= limit, "expected 1 to 4,096 parameters in nonempty groups")
    return items


def _check_slots(settings):
    slots = settings[0].slots
    require(all(s.slots == slots for s in settings),
            "all SGD groups must use momentum or all must omit it")


class Optimizer:
    """Fixed, ordered parameter groups with per-leaf counters and one atomic step."""

    def __init__(self, params, config):
        require(type(config) in (SGD, Adam, AdamW), "expected SGD, Adam or AdamW")
        values = _parameters(params)
        if not isinstance(values[0], Mapping):
            values = ({"params": values},)
        defaults = asdict(config)
        self._keys = tuple(defaults)
        groups, settings = [], []
        remaining = MAX_NODES
        for group in values:
            require(type(group) is dict and "params" in group, "expected parameter group dictionaries")
            require(group.keys() <= defaults.keys() | {"params"}, "unknown optimizer group option")
            members = group["params"]
            if isinstance(members, Tensor):
                members = [members]
            members = _parameters(members, remaining)
            require(all(isinstance(p, Tensor) and p.is_leaf for p in members),
                    "the optimizer expects leaf tensors")
            groups.append(members)
            remaining -= len(members)
            settings.append(type(config)(**{k: group.get(k, v) for k, v in defaults.items()}))
        _check_slots(settings)
        self._groups = tuple(groups)
        self._params = tuple(p for group in groups for p in group)
        self._group_for = {p: i for i, group in enumerate(groups) for p in group}
        require(len(self._group_for) == len(self._params), "duplicate optimizer parameter")
        self._configs, self._states, self.param_groups = self._prepared(tuple(settings), {})

    def _prepared(self, configs, states):
        groups = [dict(asdict(c), params=list(members))
                  for c, members in zip(configs, self._groups, strict=True)]
        return configs, states, groups

    @property
    def lr(self):
        require(len(self._groups) == 1, "use param_groups[i]['lr'] for multiple groups")
        return self.param_groups[0]["lr"]

    @lr.setter
    def lr(self, value):
        require(len(self._groups) == 1, "use param_groups[i]['lr'] for multiple groups")
        self.param_groups[0]["lr"] = _bounded(value, "learning rate")

    def _check_groups(self):
        require(type(self.param_groups) is list and len(self.param_groups) == len(self._groups),
                "optimizer group count changed")
        for group, params in zip(self.param_groups, self._groups, strict=True):
            fields(group, "params", *self._keys)
            live = group["params"]
            require(type(live) in (list, tuple) and len(live) == len(params)
                    and all(p is q for p, q in zip(live, params, strict=True)),
                    "optimizer parameters changed")

    def _settings(self):
        """Validate every live group, including those currently missing gradients."""
        self._check_groups()
        result = []
        for group, original in zip(self.param_groups, self._configs, strict=True):
            config = type(original)(**{k: group[k] for k in self._keys})
            require(config.slots == original.slots, "changing the slot count needs a new optimizer")
            if isinstance(config, Adam):
                require(config.betas == original.betas, "changing betas needs a new optimizer")
            result.append(config)
        return tuple(result)

    def zero_grad(self, set_to_none=True):
        from .nn import _zero_grad
        self._check_groups()
        _zero_grad(self._params, set_to_none)

    def step(self, closure=None):
        """Run an optional gradient closure once, update active leaves and return its loss.

        Missing gradients skip both the step counter and weight decay. Changes
        made by the closure itself are outside the checked update.
        """
        loss = None
        if closure is not None:
            require(callable(closure), "expected a callable closure")
            self._settings()
            with enable_grad():
                loss = closure()
        configs = self._settings()
        slots = configs[0].slots
        active = [p for p in self._params if p.grad is not None]
        if not active:
            return loss
        size = sum(8*p.numel() for p in active)
        require(size*(2+slots) + 68*len(active) + 8 <= 512 << 20,
                "optimizer request exceeds 512 MiB")
        packet = bytearray(struct.pack("<4sHBB", b"OPT1", len(active), slots, 0))
        prepared = []
        for p in active:
            config = configs[self._group_for[p]]
            state = self._states.get(p, _State())
            require(state.count < MAX_UPDATES, "optimizer step limit reached")
            powers, args = _advance(config, state)
            packet.extend(struct.pack("<HH8d", *matrix(p.shape), config.lr, 1.0, *args))
            packet.extend(p._node.read())
            if not state.buffers:
                packet.extend(bytes(8*p.numel()*slots))
            for slot in state.buffers:
                packet.extend(slot)
            packet.extend(p.grad._node.read())
            prepared.append((p, state.count+1, powers))
        payload = invoke(packet, size * (1+slots))
        self._commit(prepared, configs[0], payload)
        return loss

    def run(self, losses, *, max_grad_norm=None, verify=None, repeat=None):
        """Train scalar loss graphs in order, rebinding this optimizer's leaves after each step.

        Pass a GraphRun as verify to check the schedule and its exact output
        before applying anything. max_grad_norm enables per-step global L2
        clipping. Each graph uses its own constants and the
        same participating parameters. Runs ignore and clear their .grad fields.

        Pass repeat=n with one scalar loss to store its graph only once.
        Every update recomputes the graph. Data and dropout masks stay fixed.
        """
        from .graph_run import train
        return train(self, losses, max_grad_norm, verify, repeat)

    def _commit(self, prepared, config, payload, *, clear=False):
        pos = 0
        changes = []
        for p, count, powers in prepared:
            n = p.numel() * 8
            value = payload[pos:pos+n]
            pos += n
            slots = tuple(payload[pos+n*i:pos+n*(i+1)] for i in range(config.slots))
            pos += config.slots*n
            changes.append((p, value, _State(count, slots, powers)))
        require(pos == len(payload), "unexpected optimizer result length")
        for p, value, state in changes:
            p._replace(value)
            if clear:
                p.grad = None
            self._states[p] = state

    @property
    def state(self):
        """Detached snapshots of step numbers, velocities and moments."""
        names = _names(self._configs[0])
        return {p: dict(step=s.count, **{k: Tensor._leaf(p.shape, v)
                                        for k, v in zip(names, s.buffers, strict=True)})
                for p, s in self._states.items()}

    def _indices(self):
        """Canonical positional IDs for state dictionaries and persisted group boundaries."""
        start = 0
        for group in self._groups:
            yield list(range(start, start + len(group)))
            start += len(group)

    def state_dict(self):
        ids = {p: i for i, p in enumerate(self._params)}
        return {
            "state": {ids[p]: s for p, s in self.state.items()},
            "param_groups": [dict(asdict(config), params=indices)
                             for config, indices in zip(self._settings(), self._indices(), strict=True)],
        }

    def _checked_state(self, state_dict):
        self._check_groups()
        fields(state_dict, "state", "param_groups")
        groups, states = state_dict["param_groups"], state_dict["state"]
        require(type(groups) is list and len(groups) == len(self._groups),
                "optimizer group count mismatch")
        configs = []
        for group, expected in zip(groups, self._indices(), strict=True):
            require(type(group) is dict and set(group) == set(self._keys) | {"params"},
                    "optimizer type mismatch")
            ids = group["params"]
            require(type(ids) is list and all(type(i) is int for i in ids) and ids == expected,
                    "optimizer parameter order mismatch")
            configs.append(type(self._configs[0])(**{k: group[k] for k in self._keys}))
        _check_slots(configs)
        names = _names(configs[0])
        require(type(states) is dict, "invalid optimizer buffers")
        updates = {}
        for i, s in states.items():
            p = self._params[integer("parameter index", i, 0, len(self._params)-1)]
            config = configs[self._group_for[p]]
            require(type(s) is dict and set(s) == set(names) | {"step"}, "missing optimizer field")
            count = integer("step", s["step"], 1, MAX_UPDATES)
            buffers = []
            for key in names:
                value = s[key]
                require(isinstance(value, Tensor) and value.shape == p.shape,
                        f"optimizer buffer shape mismatch at {i}")
                raw = value._node.read()
                if key == "exp_avg_sq":
                    require(all(x >= 0 for x in memoryview(raw).cast("d")), "negative second moment")
                buffers.append(raw)
            betas = config.betas if isinstance(config, Adam) else None
            updates.setdefault(betas, []).append((count, i, tuple(buffers)))
        # Reconstruct each distinct pair of Adam powers in the uninterrupted
        # multiplication order, sharing work across groups and skipped leaves.
        new = {}
        for betas, entries in updates.items():
            done = 0
            a = b = 1.0
            for count, i, buffers in sorted(entries):
                if betas is not None:
                    for _ in range(done, count):
                        a *= betas[0]
                        b *= betas[1]
                    done = count
                new[self._params[i]] = _State(count, buffers, (a, b))
        return self._prepared(tuple(configs), new)

    def load_state_dict(self, state_dict):
        self._configs, self._states, self.param_groups = self._checked_state(state_dict)
