# SPDX-License-Identifier: Apache-2.0
"""Host-side learning-rate schedules for bound, single-group optimizers."""

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping
import math

from boros_run.records import fields, require
from .data import MAX_UPDATES, integer, number
from .tensor import Tensor

__all__ = [
    "LRScheduler", "StepLR", "MultiStepLR", "ExponentialLR", "LinearLR",
    "ConstantLR", "CosineAnnealingLR", "SequentialLR", "ReduceLROnPlateau",
]


def _count(name, value):
    return integer(name, value, 0, MAX_UPDATES)


def _positive(name, value):
    return integer(name, value, 1, MAX_UPDATES)


def _nonnegative(name, value):
    require(type(value) in (int, float), f"invalid {name}")
    return number(name, value, 0, 2.0**200)


def _unit(name, value):
    x = _nonnegative(name, value)
    require(x <= 1, f"{name} must be at most 1")
    return x


def _start(name, value):
    x = _unit(name, value)
    require(x > 0, f"{name} must be positive")
    return x


def _reduction(name, value):
    x = _unit(name, value)
    require(x < 1, f"{name} must be below 1")
    return x


def _choice(*allowed):
    def check(name, value):
        require(type(value) is str and value in allowed, f"invalid {name}")
        return value
    return check


def _rate_list(name, values):
    require(type(values) is list and len(values) == 1, f"expected one {name}")
    return _nonnegative(name, values[0])


def _milestones(name, values):
    require(isinstance(values, Iterable) and not isinstance(values, (str, bytes, Mapping)),
            "expected an iterable of milestones")
    result = []
    for value in values:
        require(len(result) < MAX_UPDATES, "too many milestones")
        result.append(_count(name, value))
    return tuple(sorted(result))


class LRScheduler:
    """Common single-group interface. Save the optimizer and scheduler together."""

    _options = {}

    def _bind(self, optimizer, **options):
        from .optim import Optimizer

        require(isinstance(optimizer, Optimizer), "expected a bound optimizer")
        self.optimizer = optimizer
        self.last_epoch = 0
        self._last_lr = optimizer._settings().lr
        for name, check in self._options.items():
            setattr(self, name, check(name, options[name]))

    def _publish(self, epoch, rate):
        # The optimizer validates the new rate before either object advances.
        self.optimizer.lr = rate
        self.last_epoch = epoch
        self._last_lr = self.optimizer.lr

    def get_last_lr(self):
        """Return a snapshot of the rate set by the most recent step."""
        return [self._last_lr]

    def state_dict(self):
        """Return detached JSON data without the optimizer or executable code."""
        values = {"name": type(self).__name__, "last_epoch": self.last_epoch,
                  "_last_lr": self.get_last_lr()}
        for name in self._options:
            value = getattr(self, name)
            values[name] = list(value) if isinstance(value, tuple) else value
        return values

    def _read(self, state, *extra, inactive=False):
        fields(state, "name", "last_epoch", "_last_lr", *self._options, *extra)
        require(type(state["name"]) is str and state["name"] == type(self).__name__,
                "scheduler type mismatch")
        values = {"last_epoch": integer("last epoch", state["last_epoch"],
                                        -1 if inactive else 0, MAX_UPDATES),
                  "_last_lr": _rate_list("last learning rate", state["_last_lr"])}
        for name, check in self._options.items():
            if name == "milestones":
                require(type(state[name]) is list, "expected a list of milestones")
            values[name] = check(name, state[name])
        return values

    def load_state_dict(self, state_dict):
        """Restore validated scheduler state. Load the optimizer's rate separately."""
        values = self._checked_state(state_dict)
        self.__dict__.update(values)
        if "_base_lr" in values:
            self.optimizer._initial_lr = self._base_lr


class _EpochLR(LRScheduler):
    def __init__(self, optimizer, last_epoch, **options):
        self._bind(optimizer, **options)
        epoch = integer("last epoch", last_epoch, -1, MAX_UPDATES - 1) + 1
        # Keep the shared starting rate out of the optimizer group and its
        # checkpoint schema, including while assembling a SequentialLR.
        require(epoch == 0 or hasattr(optimizer, "_initial_lr"),
                "resuming requires an initial rate, use load_state_dict")
        self._base_lr = getattr(optimizer, "_initial_lr", self._last_lr)
        self._publish(epoch, self._compute(epoch, self._last_lr, initial=True))
        optimizer._initial_lr = self._base_lr

    @property
    def base_lrs(self):
        return [self._base_lr]

    def state_dict(self):
        return dict(super().state_dict(), base_lrs=self.base_lrs)

    def _checked_state(self, state, *, inactive=False):
        values = self._read(state, "base_lrs", inactive=inactive)
        values["_base_lr"] = _rate_list("base learning rate", state["base_lrs"])
        return values

    def _compute(self, epoch, current, *, initial=False):
        try:
            return self._rate(epoch, current, initial)
        except ArithmeticError as exc:
            raise ValueError("cannot represent scheduled learning rate") from exc

    def get_lr(self):
        """Evaluate the current epoch's multiplier again. Use get_last_lr to inspect."""
        value = self._compute(self.last_epoch, self.optimizer._settings().lr)
        return [_nonnegative("learning rate", value)]

    def step(self, epoch=None):
        """Advance once from the live rate or select an epoch from the base rate."""
        current = self.optimizer._settings().lr
        if epoch is None:
            epoch = self.last_epoch + 1
        else:
            current = None
        _count("epoch", epoch)
        self._publish(epoch, self._compute(epoch, current))


class StepLR(_EpochLR):
    """Multiply the rate by gamma every step_size calls."""

    _options = {"step_size": _positive, "gamma": _nonnegative}

    def __init__(self, optimizer, step_size, gamma=0.1, last_epoch=-1):
        super().__init__(optimizer, last_epoch, step_size=step_size, gamma=gamma)

    def _rate(self, epoch, current, initial):
        if current is None:
            return self._base_lr * self.gamma ** (epoch // self.step_size)
        return current * self.gamma if epoch and epoch % self.step_size == 0 else current


class MultiStepLR(_EpochLR):
    """Apply gamma once for each matching milestone, including repeats."""

    _options = {"milestones": _milestones, "gamma": _nonnegative}

    def __init__(self, optimizer, milestones, gamma=0.1, last_epoch=-1):
        super().__init__(optimizer, last_epoch, milestones=milestones, gamma=gamma)

    def _rate(self, epoch, current, initial):
        end = bisect_right(self.milestones, epoch)
        if current is None:
            return self._base_lr * self.gamma ** end
        return current * self.gamma ** (end - bisect_left(self.milestones, epoch))


class ExponentialLR(_EpochLR):
    """Multiply the current rate by gamma after each interval."""

    _options = {"gamma": _nonnegative}

    def __init__(self, optimizer, gamma, last_epoch=-1):
        super().__init__(optimizer, last_epoch, gamma=gamma)

    def _rate(self, epoch, current, initial):
        if current is None:
            return self._base_lr * self.gamma ** epoch
        return current if initial else current * self.gamma


class LinearLR(_EpochLR):
    """Interpolate multiplicative factors over total_iters intervals."""

    _options = {"start_factor": _start, "end_factor": _unit, "total_iters": _positive}

    def __init__(self, optimizer, start_factor=1.0/3, end_factor=1.0, total_iters=5, last_epoch=-1):
        super().__init__(optimizer, last_epoch, start_factor=start_factor,
                         end_factor=end_factor, total_iters=total_iters)

    def _rate(self, epoch, current, initial):
        if current is not None:
            if epoch == 0:
                return current * self.start_factor
            if initial or epoch > self.total_iters:
                return current
        # The recursive formula can round a zero endpoint slightly negative.
        if epoch >= self.total_iters and self.end_factor == 0:
            return 0.0
        delta = self.end_factor - self.start_factor
        if current is None:
            fraction = delta * min(epoch, self.total_iters) / self.total_iters
            return self._base_lr * (self.start_factor + fraction)
        prior = self.total_iters * self.start_factor + (epoch - 1) * delta
        return current * (1 + delta / prior)


class ConstantLR(_EpochLR):
    """Reduce the initial rate for total_iters intervals, then undo the factor."""

    _options = {"factor": _start, "total_iters": _positive}

    def __init__(self, optimizer, factor=1.0/3, total_iters=5, last_epoch=-1):
        super().__init__(optimizer, last_epoch, factor=factor, total_iters=total_iters)

    def _rate(self, epoch, current, initial):
        if current is None:
            return self._base_lr * self.factor if epoch < self.total_iters else self._base_lr
        if epoch == 0:
            return current * self.factor
        return current * (1.0 / self.factor) if epoch == self.total_iters else current


class CosineAnnealingLR(_EpochLR):
    """Follow the cosine cycle, reaching eta_min after T_max intervals."""

    _options = {"T_max": _positive, "eta_min": _nonnegative}

    def __init__(self, optimizer, T_max, eta_min=0.0, last_epoch=-1):
        super().__init__(optimizer, last_epoch, T_max=T_max, eta_min=eta_min)

    def _rate(self, epoch, current, initial):
        if initial:
            return current
        scale = 1 + math.cos(math.pi * epoch / self.T_max)
        span = self._base_lr - self.eta_min
        if current is None:
            return self.eta_min + span * scale / 2
        # The recursive denominator vanishes just after a minimum.
        if (epoch - 1) % (2 * self.T_max) == self.T_max:
            return current + span * (1 - math.cos(math.pi / self.T_max)) / 2
        prior = 1 + math.cos(math.pi * (epoch - 1) / self.T_max)
        return scale / prior * (current - self.eta_min) + self.eta_min


class SequentialLR(LRScheduler):
    """Run consecutive schedules, starting each phase at its own epoch zero."""

    def __init__(self, optimizer, schedulers, milestones, last_epoch=-1):
        self._bind(optimizer)
        require(type(last_epoch) is int and last_epoch == -1,
                "use load_state_dict to resume a sequence")
        require(type(schedulers) in (list, tuple) and schedulers,
                "expected a nonempty sequence of schedulers")
        require(all(isinstance(s, _EpochLR) and s.optimizer is optimizer and s.last_epoch == 0
                    for s in schedulers), "expected fresh epoch schedulers on the same optimizer")
        require(len(set(schedulers)) == len(schedulers), "duplicate scheduler")
        require(all(s._base_lr == schedulers[0]._base_lr for s in schedulers),
                "inconsistent base rate")
        self._schedulers = tuple(schedulers)
        self._milestones = self._boundaries(milestones)
        first = schedulers[0]
        first._publish(0, first._compute(0, first._base_lr, initial=True))
        for scheduler in schedulers[1:]:
            scheduler.last_epoch = -1
        self._last_lr = first._last_lr

    def _boundaries(self, milestones):
        require(type(milestones) in (list, tuple) and len(milestones) == len(self._schedulers) - 1,
                "expected one milestone between each pair of schedulers")
        steps = tuple(_positive("milestone", x) for x in milestones)
        require(all(a < b for a, b in zip(steps, steps[1:])), "milestones must increase")
        return steps

    def step(self):
        epoch = _count("epoch", self.last_epoch + 1)
        index = bisect_right(self._milestones, epoch)
        child = self._schedulers[index]
        child.step(0 if index and epoch == self._milestones[index - 1] else None)
        self.last_epoch = epoch
        self._last_lr = child._last_lr

    def state_dict(self):
        return dict(super().state_dict(), _milestones=list(self._milestones),
                    _schedulers=[s.state_dict() for s in self._schedulers])

    def load_state_dict(self, state_dict):
        values = self._read(state_dict, "_milestones", "_schedulers")
        require(type(state_dict["_milestones"]) is list, "expected a list of milestones")
        milestones = self._boundaries(state_dict["_milestones"])
        states = state_dict["_schedulers"]
        require(type(states) is list and len(states) == len(self._schedulers), "wrong phase count")
        checked = []
        epoch = values["last_epoch"]
        start = 0
        for i, (child, state) in enumerate(zip(self._schedulers, states, strict=True)):
            end = milestones[i] if i < len(milestones) else MAX_UPDATES + 1
            record = child._checked_state(state, inactive=True)
            expected = max(-1, min(epoch, end - 1) - start)
            require(record["last_epoch"] == expected, "inconsistent phase epoch")
            if start <= epoch < end:
                require(record["_last_lr"] == values["_last_lr"], "inconsistent phase rate")
            if checked:
                require(record["_base_lr"] == checked[0]["_base_lr"], "inconsistent base rate")
            checked.append(record)
            start = end
        # All child records must pass before updating any live scheduler.
        for child, record in zip(self._schedulers, checked, strict=True):
            child.__dict__.update(record)
        self.optimizer._initial_lr = checked[0]["_base_lr"]
        self._milestones = milestones
        self.__dict__.update(values)


class ReduceLROnPlateau(LRScheduler):
    """Reduce the rate after more than patience consecutive misses."""

    _options = {"mode": _choice("min", "max"), "factor": _reduction, "patience": _count,
                "threshold": _nonnegative, "threshold_mode": _choice("rel", "abs"),
                "cooldown": _count, "min_lr": _nonnegative, "eps": _nonnegative}

    def __init__(self, optimizer, mode="min", factor=0.1, patience=10, threshold=1e-4,
                 threshold_mode="rel", cooldown=0, min_lr=0, eps=1e-8):
        if isinstance(min_lr, (list, tuple)):
            require(len(min_lr) == 1, "expected one minimum rate")
            min_lr = min_lr[0]
        self._bind(optimizer, mode=mode, factor=factor, patience=patience, threshold=threshold,
                   threshold_mode=threshold_mode, cooldown=cooldown, min_lr=min_lr, eps=eps)
        self.best = math.inf if self.mode == "min" else -math.inf
        self.cooldown_counter = self.num_bad_epochs = 0

    @property
    def min_lrs(self):
        return [self.min_lr]

    @property
    def in_cooldown(self):
        return self.cooldown_counter > 0

    def _better(self, metric):
        margin = self.threshold if self.mode == "max" else -self.threshold
        boundary = self.best * (1 + margin) if self.threshold_mode == "rel" else self.best + margin
        return metric > boundary if self.mode == "max" else metric < boundary

    def step(self, metrics, epoch=None):
        """Observe one validation metric. Ties use strict threshold comparisons."""
        if isinstance(metrics, Tensor):
            metrics = metrics.item()
        require(not isinstance(metrics, (str, bytes)), "expected a numeric metric")
        metric = number("metric", metrics)
        epoch = _count("epoch", self.last_epoch + 1 if epoch is None else epoch)
        rate = self.optimizer._settings().lr
        best, bad = (metric, 0) if self._better(metric) else (self.best, self.num_bad_epochs + 1)
        cooldown = self.cooldown_counter
        if cooldown:
            cooldown -= 1
            bad = 0
        if bad > self.patience:
            reduced = max(rate * self.factor, self.min_lr)
            if rate - reduced > self.eps:
                rate = reduced
            cooldown, bad = self.cooldown, 0
        self._publish(epoch, rate)
        self.best, self.num_bad_epochs, self.cooldown_counter = best, bad, cooldown

    def state_dict(self):
        # Keep the unobserved sentinel representable in strict JSON.
        return dict(super().state_dict(), best=None if math.isinf(self.best) else self.best,
                    num_bad_epochs=self.num_bad_epochs, cooldown_counter=self.cooldown_counter)

    def _checked_state(self, state):
        values = self._read(state, "best", "num_bad_epochs", "cooldown_counter")
        bad = integer("bad epochs", state["num_bad_epochs"], 0, values["patience"])
        cooldown = integer("cooldown counter", state["cooldown_counter"], 0, values["cooldown"])
        require(not (bad and cooldown), "bad epochs during cooldown")
        best = state["best"]
        if best is None:
            # In min/rel mode a threshold >= 1 can never improve on +inf.
            unreachable = (values["mode"] == "min" and values["threshold_mode"] == "rel"
                           and values["threshold"] >= 1)
            require(unreachable or not (values["last_epoch"] or bad or cooldown),
                    "missing best metric")
            best = math.inf if values["mode"] == "min" else -math.inf
        else:
            require(type(best) in (int, float), "invalid best metric")
            best = number("best metric", best)
        return dict(values, best=best, num_bad_epochs=bad, cooldown_counter=cooldown)
