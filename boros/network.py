# SPDX-License-Identifier: Apache-2.0
"""An immutable dense model. Rattle performs the training, replay and forward pass."""

from dataclasses import dataclass, field, replace
import struct

from boros_run.records import (
    decode_record, digest, encode, fields, require, unhex, unique_write,
)
from verify.packet import read, size
from verify.differences import explain
from . import runtime
from .data import (
    Dataset, LIMIT, MAX_EPOCHS, MAX_ROWS, MAX_UPDATES, MODULUS, Phase,
    initialize, integer, merge, number, rows,
)


_INHERIT = object()


def _signature_tools():
    try:
        from boros_run import signing
    except ImportError as exc:
        raise ValueError("install boros_run/requirements.txt to sign or verify signatures") from exc
    return signing


def _exact_float(value):
    return struct.unpack("<d", unhex(value, 8))[0]


def _wire(value):
    return struct.pack("<d", value).hex()


def _limits(phases, count):
    require(len(phases) <= 4096, "too many schedule changes")
    require(sum(p.epochs for p in phases) <= MAX_EPOCHS, "too many epochs")
    require(sum(p.updates(count) for p in phases) <= MAX_UPDATES, "too many total updates")


@dataclass(frozen=True, slots=True)
class _State:
    parameters: bytes
    count: int = 0
    dataset: str | None = None
    phases: tuple[Phase, ...] = ()
    replay_required: bool = field(default=False, compare=False, hash=False)
    signing_required: bool = field(default=False, compare=False, hash=False)


@dataclass(frozen=True, init=False, slots=True)
class Sequential:
    """A Linear stack with ReLU between adjacent layers and a linear output.

    Supply all widths, including input and output. Use classifier=True for
    integer labels and argmax predictions. Training returns a new model.
    """

    widths: tuple[int, ...]
    seed: int
    scale: float
    classifier: bool
    _state: _State

    def __init__(self, *widths, seed=12345, scale=1.0, classifier=False):
        require(2 <= len(widths) <= 65, "expected an input width and 1–64 layers")
        for width in widths:
            integer("width", width, 1, 64)
        integer("seed", seed, 0 if len(widths) == 2 else 1, MODULUS - 1)
        require(type(classifier) is bool and (not classifier or widths[-1] >= 2),
                "classification requires at least two outputs")
        scale = number("input scale", scale, 0, LIMIT)
        require(scale > 0, "input scale must be positive")
        object.__setattr__(self, "widths", widths)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "classifier", classifier)
        object.__setattr__(self, "_state", _State(initialize(widths, seed)))

    def _with(self, state):
        updated = object.__new__(Sequential)
        for name in ("widths", "seed", "scale", "classifier"):
            object.__setattr__(updated, name, getattr(self, name))
        object.__setattr__(updated, "_state", state)
        return updated

    @property
    def parameters(self):
        """Concatenated BOROSLN1 layers in forward order."""
        return self._state.parameters

    @property
    def epochs(self):
        return sum(p.epochs for p in self._state.phases)

    @property
    def updates(self):
        return sum(p.updates(self._state.count) for p in self._state.phases)

    @property
    def schedule(self):
        return self._state.phases

    @property
    def replay_required(self):
        """A loaded training history still needs an arithmetic check."""
        return self._state.replay_required

    @property
    def signing_required(self):
        """Saving a continuation of a signed checkpoint needs a signing key."""
        return self._state.signing_required

    def __repr__(self):
        architecture = ", ".join(map(str, self.widths))
        return (f"Sequential({architecture}, classifier={self.classifier}, "
                f"epochs={self.epochs}, updates={self.updates})")

    def _dataset(self, x, y):
        data = Dataset(x, y, self)
        if self._state.dataset is not None:
            require(self._state.dataset == data.digest and self._state.count == data.count,
                    "the ordered training data differs from this checkpoint")
        return data

    def _phase(self, epochs, lr, batch_size, shuffle_seed):
        last = self.schedule[-1] if self.schedule else Phase(1, 0.01, 64, 1709)
        return Phase(epochs, last.lr if lr is None else lr,
                     last.batch_size if batch_size is None else batch_size,
                     last.shuffle_seed if shuffle_seed is _INHERIT else shuffle_seed)

    def fit(self, x, y, *, epochs=1, lr=None, batch_size=None, shuffle_seed=_INHERIT):
        """Return a new model after additional complete passes over the same dataset.

        Continue the last rate, batch size and shuffle seed unless overridden.
        Initial defaults are 0.01, 64 and 1709. Pass shuffle_seed=None for row
        order. Each update divides lr by its actual number of observations.
        """
        phase = self._phase(epochs, lr, batch_size, shuffle_seed)
        data = self._dataset(x, y)
        phases = merge(self.schedule, phase)
        _limits(phases, data.count)
        if self._state.replay_required:
            self._replay(data)
        new = runtime.execute(self.parameters, self.widths, data, (phase,), self.epochs)
        return self._with(_State(new, data.count, data.digest, phases,
                                 signing_required=self.signing_required))

    def _replay(self, data, *, expanded=False):
        require(self.schedule, "an untrained model has no updates to replay")
        initial = initialize(self.widths, self.seed)
        runtime.execute(initial, self.widths, data, self.schedule, claim=self.parameters,
                        expanded=expanded)

    def verify(self, x=None, y=None, *, expanded=False):
        """Replay every update. Set expanded=True to force independent dense batch decoding."""
        require(type(expanded) is bool, "expanded must be a boolean")
        if not self.schedule:
            require(x is None and y is None, "an initial model has no training data to verify")
            require(self.parameters == initialize(self.widths, self.seed),
                    "initial parameters differ from the specified seed")
            return True
        require(x is not None and y is not None, "verification requires the original training data")
        self._replay(self._dataset(x, y), expanded=expanded)
        # Cache only successful verification of this immutable model. This flag is
        # excluded from equality, the checkpoint bytes and the hash.
        if self._state.replay_required:
            object.__setattr__(self, "_state", replace(self._state, replay_required=False))
        return True

    def diagnose(self, x, y, *, limit=16):
        """Return a difference report against replay, without accepting a checkpoint."""
        integer("limit", limit, 0, 4096)
        require(self.schedule, "an untrained model has no updates to diagnose")
        initial = initialize(self.widths, self.seed)
        mask = runtime.execute(initial, self.widths, self._dataset(x, y), self.schedule,
                               claim=self.parameters, differences=True)
        return explain(mask, self.parameters, self.widths, limit=limit)

    def scores(self, x):
        """Compute rows of raw output values using the pinned Rattle forward pass."""
        return runtime.predict(self, rows(x, self.widths[0], self.scale))

    def predict(self, x):
        """For classifiers, ties go to the first output. Regression returns a matrix."""
        scores = self.scores(x)
        if self.classifier:
            return [max(range(len(row)), key=row.__getitem__) for row in scores]
        return scores

    def evaluate(self, x, y):
        """Evaluate held-out data. The host calculates metrics from Rattle scores."""
        data = Dataset(x, y, self)
        scores = runtime.predict(self, data.x)
        total = 0.0
        correct = 0
        for prediction, row in zip(scores, data.y, strict=True):
            target = struct.unpack(f"<{data.n}d", row)
            for p, t in zip(prediction, target, strict=True):
                total += (p - t) * (p - t)
            if self.classifier:
                correct += int(max(range(data.n), key=prediction.__getitem__) == target.index(1.0))
        result = {"rows": data.count, "sse": total, "mse": total / (data.count * data.n)}
        if self.classifier:
            result.update(correct=correct, accuracy=correct / data.count)
        return result

    def _description(self):
        return {
            "format": "BOROSNET1", "widths": list(self.widths), "seed": self.seed,
            "classifier": self.classifier, "scale": _wire(self.scale),
            "rows": self._state.count, "data": self._state.dataset,
            "phases": [
                {"epochs": p.epochs, "lr": _wire(p.lr), "batch": p.batch_size,
                 "shuffle": p.shuffle_seed} for p in self.schedule
            ],
            "parameters": self.parameters.hex(),
        }

    def save(self, path, *, sign_with=None):
        """Write a new checkpoint and return its SHA-256 head for independent storage."""
        require(not self.signing_required or sign_with is not None,
                "use sign_with to save the continuation of a signed checkpoint")
        body = self._description()
        if sign_with is not None:
            require(not self._state.replay_required, "replay a loaded model before signing it")
            tools = _signature_tools()
            record = tools.sign(tools.private_key(sign_with), "network", body)
        else:
            record = {"body": body, "sha256": digest(encode(body))}
        encoded = encode(record)
        unique_write(path, encoded)
        return digest(encoded)

    @classmethod
    def load(cls, path, *, owner=None, expect=None):
        """Read data only. A signed file requires the public key and an external head."""
        identity = _signature_tools().public_id(owner) if owner is not None else None
        return cls._load(path, identity, expect)

    @classmethod
    def _load(cls, path, identity, expect):
        raw = read(path, 8 << 20)
        if expect is not None:
            unhex(expect, 32)
            require(digest(raw) == expect, "checkpoint differs from the pinned head")
        record = decode_record(raw)
        signed = identity is not None or "signature" in record
        if signed:
            require(identity is not None and expect is not None,
                    "signed checkpoints require both a trusted owner key and a pinned head")
            tools = _signature_tools()
            body = tools.authenticate(record, "network", identity)
        else:
            fields(record, "body", "sha256")
            body = record["body"]
            require(digest(encode(body)) == record["sha256"], "checkpoint checksum mismatch")
        fields(body, "format", "widths", "seed", "classifier", "scale", "rows",
               "data", "phases", "parameters")
        require(body["format"] == "BOROSNET1" and type(body["widths"]) is list,
                "expected a BOROSNET1 model")
        require(2 <= len(body["widths"]) <= 65, "invalid network depth")
        model = cls(*body["widths"], seed=body["seed"], scale=_exact_float(body["scale"]),
                    classifier=body["classifier"])
        dims = model.widths
        length = sum(size(k, n) for k, n in zip(dims, dims[1:]))
        params = runtime.layers(unhex(body["parameters"], length), dims)
        require(type(body["phases"]) is list and len(body["phases"]) <= 4096,
                "invalid training schedule")
        phases = []
        for p in body["phases"]:
            fields(p, "epochs", "lr", "batch", "shuffle")
            phase = Phase(p["epochs"], _exact_float(p["lr"]), p["batch"], p["shuffle"])
            if phases:
                require(len(merge((phases[-1],), phase)) == 2, "redundant adjacent phases")
            phases.append(phase)
        count = integer("rows", body["rows"], int(bool(phases)), MAX_ROWS)
        _limits(phases, count)
        if not phases:
            require(body["data"] is None and count == 0 and params == model.parameters,
                    "inconsistent initial model")
            return model._with(_State(params, signing_required=signed))
        unhex(body["data"], 32)
        return model._with(_State(params, count, body["data"], tuple(phases),
                                  replay_required=True, signing_required=signed))
