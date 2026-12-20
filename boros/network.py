# SPDX-License-Identifier: Apache-2.0
"""An immutable dense model. Rattle performs the training, replay and forward pass."""

from dataclasses import dataclass, field, replace
import struct

from boros_run.records import (
    decode_record, digest, encode, fields, require, unhex, unique_write,
)
from verify.packet import read, size
from verify.differences import explain
from . import optim, runtime, wide
from .data import (
    Dataset, LIMIT, MAX_EPOCHS, MAX_ROWS, MAX_UPDATES, MODULUS, Phase,
    initialize, integer, merge, number, rows,
)


_INHERIT = object()
_V2 = b"BOROSNET2"
_HEADER = struct.Struct("<9sI")
_MAX_METADATA = 8 << 20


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
    loss: str
    optimizer: optim.SGD | optim.Adam | optim.AdamW
    _wide: bool
    _state: _State

    def __init__(self, *widths, seed=12345, scale=1.0, classifier=False,
                 loss="squared_error", optimizer=None):
        self._configure(widths, seed, scale, classifier, loss, optimizer)
        object.__setattr__(self, "_state", _State(self._initial()))

    def _configure(self, widths, seed, scale, classifier, loss, optimizer):
        require(2 <= len(widths) <= 65, "expected an input width and 1–64 layers")
        for width in widths:
            integer("width", width, 1, 4096)
        require(type(loss) is str and loss in ("squared_error", "mse", "cross_entropy"),
                "expected squared_error, mse or cross_entropy")
        require(loss != "cross_entropy" or classifier is True, "cross_entropy requires classifier=True")
        require(optimizer is None or type(optimizer) in (optim.SGD, optim.Adam, optim.AdamW),
                "expected optim.SGD, optim.Adam or optim.AdamW")
        use_v2 = max(widths) > 64 or loss != "squared_error" or optimizer is not None
        integer("seed", seed, 0 if len(widths) == 2 else 1, MODULUS - 1)
        require(type(classifier) is bool and (not classifier or widths[-1] >= 2),
                "classification requires at least two outputs")
        scale = number("input scale", scale, 0, LIMIT)
        require(scale > 0, "input scale must be positive")
        object.__setattr__(self, "widths", widths)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "classifier", classifier)
        object.__setattr__(self, "loss", loss)
        object.__setattr__(self, "optimizer", optimizer if optimizer is not None else optim.SGD())
        object.__setattr__(self, "_wide", use_v2)

    def _initial(self):
        if self._wide:
            return wide.initialize(self.widths, self.seed, self.optimizer.slots)
        return initialize(self.widths, self.seed)

    def _with(self, state):
        updated = object.__new__(Sequential)
        for name in ("widths", "seed", "scale", "classifier", "loss", "optimizer", "_wide"):
            object.__setattr__(updated, name, getattr(self, name))
        object.__setattr__(updated, "_state", state)
        return updated

    @property
    def parameters(self):
        """Forward-order weight and bias bytes. Legacy models include BOROSLN1 headers."""
        if self._wide:
            return wide.values(self.state_bytes, self.widths, self.optimizer.slots)
        return self.state_bytes

    @property
    def state_bytes(self):
        """Complete numerical state, including every optimizer slot."""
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
        extra = f"loss={self.loss!r}, optimizer={self.optimizer!r}, " if self._wide else ""
        return (f"Sequential({architecture}, classifier={self.classifier}, "
                f"{extra}epochs={self.epochs}, updates={self.updates})")

    def prepare(self, x, y):
        """Snapshot validated rows for repeated training, replay and evaluation.

        Prepared data can be shared between models with compatible feature
        scaling, input/output widths, task and data encoding.
        """
        return Dataset(x, y, self, cache=True)

    def _dataset(self, x, y):
        data = Dataset.resolve(x, y, self)
        if self._state.dataset is not None:
            require(self._state.dataset == data.digest and self._state.count == data.count,
                    "the ordered training data differs from this checkpoint")
        return data

    def _phase(self, epochs, lr, batch_size, shuffle_seed):
        last = self.schedule[-1] if self.schedule else Phase(1, self.optimizer.lr, 64, 1709)
        phase = Phase(epochs, last.lr if lr is None else lr,
                      last.batch_size if batch_size is None else batch_size,
                      last.shuffle_seed if shuffle_seed is _INHERIT else shuffle_seed)
        self._check_phase(phase)
        return phase

    def _check_phase(self, phase):
        if self._wide:
            require(phase.lr <= 2.0**200, "learning rate above 2^200")
        else:
            require(phase.batch_size <= 64, "batch size above 64 requires an explicit optimizer")

    def _execute(self, state, data, phases, *, epoch=0, completed=0, claim=None,
                 differences=False, expanded=False):
        if self._wide:
            return wide.execute(self, state, data, phases, epoch, completed, claim=claim,
                                differences=differences, expanded=expanded)
        return runtime.execute(state, self.widths, data, phases, epoch, claim=claim,
                               differences=differences, expanded=expanded)

    def fit(self, x, y=None, *, epochs=1, lr=None, batch_size=None, shuffle_seed=_INHERIT):
        """Return a new model after additional complete passes over the same dataset.

        Continue the last rate, batch size and shuffle seed unless overridden.
        Defaults use the optimizer's lr, batch size 64 and shuffle seed 1709.
        Pass shuffle_seed=None for row order. Reduction uses the actual batch size.
        """
        phase = self._phase(epochs, lr, batch_size, shuffle_seed)
        data = self._dataset(x, y)
        phases = merge(self.schedule, phase)
        _limits(phases, data.count)
        if self._state.replay_required:
            self._replay(data)
        new = self._execute(self.state_bytes, data, (phase,), epoch=self.epochs,
                            completed=self.updates)
        return self._with(_State(new, data.count, data.digest, phases,
                                 signing_required=self.signing_required))

    def _replay(self, data, *, expanded=False):
        require(self.schedule, "an untrained model has no updates to replay")
        self._execute(self._initial(), data, self.schedule, claim=self.state_bytes,
                      expanded=expanded)

    def verify(self, x=None, y=None, *, expanded=False):
        """Replay every update. Set expanded=True to force independent dense batch decoding."""
        require(type(expanded) is bool, "expanded must be a boolean")
        if not self.schedule:
            require(x is None and y is None, "an initial model has no training data to verify")
            require(self.state_bytes == self._initial(),
                    "initial parameters differ from the specified seed")
            return True
        require(x is not None and (y is not None or type(x) is Dataset),
                "verification requires the original training data")
        self._replay(self._dataset(x, y), expanded=expanded)
        # Cache only successful verification of this immutable model. This flag is
        # excluded from equality, the checkpoint bytes and the hash.
        if self._state.replay_required:
            object.__setattr__(self, "_state", replace(self._state, replay_required=False))
        return True

    def diagnose(self, x, y=None, *, limit=16):
        """Return a difference report against replay, without accepting a checkpoint."""
        integer("limit", limit, 0, 4096)
        require(self.schedule, "an untrained model has no updates to diagnose")
        mask = self._execute(self._initial(), self._dataset(x, y), self.schedule,
                             claim=self.state_bytes, differences=True)
        if self._wide:
            return wide.explain(mask, self.state_bytes, self, limit)
        return explain(mask, self.parameters, self.widths, limit=limit)

    def scores(self, x):
        """Compute rows of raw output values using the pinned Rattle forward pass."""
        if self._wide:
            return wide.predict(self, x, 0)
        return runtime.predict(self, rows(x, self.widths[0], self.scale))

    def predict_proba(self, x):
        """Return row-wise softmax probabilities from a classifier's logits."""
        require(self.classifier, "probabilities require a classifier")
        return self._normalized(x, 1)

    def log_softmax(self, x):
        """Return stable log probabilities, including for extreme finite logits."""
        require(self.classifier, "log probabilities require a classifier")
        return self._normalized(x, 2)

    def _normalized(self, x, method):
        if self._wide:
            return wide.predict(self, x, method)
        # Reframe a BOROSLN1 classifier for the checked row normalization.
        state = bytearray()
        start = 0
        for k, n in zip(self.widths, self.widths[1:]):
            end = start + size(k, n)
            state.extend(self.parameters[start+10:end])
            start = end
        return wide.predict(self, x, method, state=state)

    def predict(self, x):
        """For classifiers, ties go to the first output. Regression returns a matrix."""
        if self.classifier:
            from .classification import classify
            return classify(self, x)
        return self.scores(x)

    def evaluate(self, x, y=None):
        """Evaluate held-out data. The host calculates metrics from Rattle scores."""
        data = Dataset.resolve(x, y, self)
        prepared = (data.x, data.packed)
        scores = (wide.predict(self, prepared, 0, prepared=True) if self._wide
                  else runtime.predict(self, data.x))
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
        if self.loss == "cross_entropy":
            logs = wide.predict(self, prepared, 2, prepared=True)
            value = 0.0
            for p, row in zip(logs, data.y, strict=True):
                value -= p[struct.unpack(f"<{data.n}d", row).index(1.0)]
            result["cross_entropy"] = value / data.count
        return result

    def _settings(self):
        body = {
            "format": "BOROSNET2" if self._wide else "BOROSNET1",
            "widths": list(self.widths), "seed": self.seed,
            "classifier": self.classifier, "scale": _wire(self.scale),
        }
        if self._wide:
            body.update(optimizer=optim.describe(self.optimizer), loss=self.loss)
        return body

    def _description(self):
        body = self._settings()
        body.update(rows=self._state.count, data=self._state.dataset, phases=[
            {"epochs": p.epochs, "lr": _wire(p.lr), "batch": p.batch_size,
             "shuffle": p.shuffle_seed} for p in self.schedule
        ])
        if self._wide:
            body.update(state_sha256=digest(self.state_bytes), updates=self.updates)
        else:
            body.update(parameters=self.parameters.hex())
        return body

    def _checkpoint(self, key):
        body = self._description()
        if key is not None:
            require(not self.replay_required, "replay a loaded model before signing it")
            record = _signature_tools().sign(key, "network", body)
        else:
            record = {"body": body, "sha256": digest(encode(body))}
        metadata = encode(record)
        require(len(metadata) <= _MAX_METADATA, "checkpoint metadata is too large")
        if self._wide:
            return _HEADER.pack(_V2, len(metadata)) + metadata + self.state_bytes
        return metadata

    def save(self, path, *, sign_with=None):
        """Write a new checkpoint and return its SHA-256 head for independent storage."""
        require(not self.signing_required or sign_with is not None,
                "use sign_with to save the continuation of a signed checkpoint")
        key = None
        if sign_with is not None:
            require(not self.replay_required, "replay a loaded model before signing it")
            key = _signature_tools().private_key(sign_with)
        encoded = self._checkpoint(key)
        unique_write(path, encoded)
        return digest(encoded)

    @classmethod
    def load(cls, path, *, owner=None, expect=None):
        """Read data only. A signed file requires the public key and an external head."""
        identity = _signature_tools().public_id(owner) if owner is not None else None
        return cls._load(path, identity, expect)

    @classmethod
    def _load(cls, path, identity, expect):
        raw = read(path, wide.MAX_STATE + _MAX_METADATA + _HEADER.size)
        if expect is not None:
            unhex(expect, 32)
            require(digest(raw) == expect, "checkpoint differs from the pinned head")
        binary = raw.startswith(_V2)
        if binary:
            require(len(raw) >= _HEADER.size, "truncated BOROSNET2 header")
            _, length = _HEADER.unpack_from(raw)
            start = _HEADER.size
            require(0 < length <= _MAX_METADATA and start+length < len(raw),
                    "invalid BOROSNET2 metadata length")
            record = decode_record(raw[start:start+length])
            state = raw[start+length:]
        else:
            require(len(raw) <= _MAX_METADATA, "legacy checkpoint above 8 MiB")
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
        extra = ("state_sha256", "updates", "loss", "optimizer") if binary else ("parameters",)
        fields(body, "format", "widths", "seed", "classifier", "scale", "rows",
               "data", "phases", *extra)
        fmt = "BOROSNET2" if binary else "BOROSNET1"
        require(body["format"] == fmt and type(body["widths"]) is list, f"expected a {fmt} model")
        require(2 <= len(body["widths"]) <= 65, "invalid network depth")
        dims = tuple(body["widths"])
        # Validate shape and payload length before allocating a seeded model.
        model = object.__new__(cls)
        model._configure(dims, body["seed"], _exact_float(body["scale"]), body["classifier"],
                         body.get("loss", "squared_error"),
                         optim.restore(body["optimizer"]) if binary else None)
        require(model._wide == binary, "incompatible checkpoint dimensions")
        if binary:
            require(digest(state) == body["state_sha256"], "checkpoint state checksum mismatch")
            params = wide.validate(state, dims, model.optimizer.slots)
        else:
            length = sum(size(k, n) for k, n in zip(dims, dims[1:]))
            params = runtime.layers(unhex(body["parameters"], length), dims)
        require(type(body["phases"]) is list and len(body["phases"]) <= 4096,
                "invalid training schedule")
        phases = []
        for p in body["phases"]:
            fields(p, "epochs", "lr", "batch", "shuffle")
            phase = Phase(p["epochs"], _exact_float(p["lr"]), p["batch"], p["shuffle"])
            model._check_phase(phase)
            if phases:
                require(len(merge((phases[-1],), phase)) == 2, "redundant adjacent phases")
            phases.append(phase)
        count = integer("rows", body["rows"], int(bool(phases)), MAX_ROWS)
        _limits(phases, count)
        if binary:
            updates = integer("updates", body["updates"], 0, MAX_UPDATES)
            require(sum(p.updates(count) for p in phases) == updates, "inconsistent optimizer step")
        if not phases:
            require(body["data"] is None and count == 0 and params == model._initial(),
                    "inconsistent initial model")
            return model._with(_State(params, signing_required=signed))
        unhex(body["data"], 32)
        return model._with(_State(params, count, body["data"], tuple(phases),
                                  replay_required=True, signing_required=signed))
