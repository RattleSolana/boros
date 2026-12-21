# SPDX-License-Identifier: Apache-2.0
"""Small BOROSNET1 models on plain Python. This path has no Rattle proof.

Its checkpoints can be verified independently with Sequential.verify on a
machine with the pinned CPU runtime. Keep the regular API fail-closed.
"""

from dataclasses import replace
import struct

from boros_run._resources import BOUND, layer, pack, size
from boros_run.records import require
from .data import Phase, rows
from .network import Sequential, _limits


def _check(model):
    require(type(model) is Sequential and not model._wide,
            "portable training supports plain SGD, squared error and widths up to 64")


def _budget(model, samples):
    widths = model.widths
    operations = sum(i*j for i, j in zip(widths[:-1], widths[1:], strict=True))
    require(samples * operations <= 100_000_000,
            "large job for portable Python, use the Rattle runtime or a smaller model")


def _decode(model):
    _check(model)
    pos = 0
    result = []
    for k, n in zip(model.widths[:-1], model.widths[1:], strict=True):
        end = pos + size(k, n)
        raw = layer(model.parameters[pos:end], k, n)
        values = list(struct.unpack_from(f"<{(k+1)*n}d", raw, 10))
        result.append((k, n, values[:-n], values[-n:]))
        pos = end
    return result


def _forward(layers, x):
    trace = [x]
    for i, (k, n, w, b) in enumerate(layers):
        result = []
        for row in x:
            y = [0.0]*n
            for t in range(k):
                a = row[t]
                offset = t*n
                for j in range(n):
                    y[j] += a*w[offset+j]
            for j in range(n):
                value = y[j]+b[j]
                y[j] = 0.0 if value < 0 and i+1 < len(layers) else value
            result.append(y)
        x = result
        trace.append(x)
    return trace


def _step(layers, x, y, rate):
    trace = _forward(layers, x)
    grad = [[2.0*(u-v) for u, v in zip(output, label, strict=True)]
            for output, label in zip(trace[-1], y, strict=True)]
    for i in reversed(range(len(layers))):
        k, n, w, b = layers[i]
        dw, db = [0.0]*(k*n), [0.0]*n
        previous = []
        for row, delta in zip(trace[i], grad, strict=True):
            for j, g in enumerate(delta):
                db[j] += g
            dx = [0.0]*k
            for t, a in enumerate(row):
                off = t*n
                acc = 0.0
                for j, g in enumerate(delta):
                    dw[off+j] += a*g
                    if i and a > 0:
                        acc += w[off+j]*g
                dx[t] = acc
            previous.append(dx)
        grad = previous
        for values, grads in ((w, dw), (b, db)):
            for j, g in enumerate(grads):
                values[j] -= rate*g
                require(abs(values[j]) <= BOUND, "training diverged, reduce the learning rate")


def _execute(initial, data, phases):
    _budget(initial, data.count*sum(p.epochs for p in phases))
    layers = _decode(initial)
    x = [struct.unpack(f"<{data.k}d", row) for row in data.x]
    y = [struct.unpack(f"<{data.n}d", row) for row in data.y]
    for indices, rate in data._batches(phases, 0):
        _step(layers, [x[j] for j in indices], [y[j] for j in indices], rate)
    return b"".join(b"BOROSLN1" + bytes([k, n]) + pack(w) + pack(b) for k, n, w, b in layers)


def fit(model, x, y=None, *, epochs=1, lr=0.01, batch_size=64, shuffle_seed=1709):
    """Fit a fresh Sequential model and return a regular Boros checkpoint object."""
    _check(model)
    require(not model.schedule and not model.signing_required, "start with a fresh unsigned model")
    phase = Phase(epochs, lr, batch_size, shuffle_seed)
    model._check_phase(phase)
    data = model._dataset(x, y)
    _limits([phase], data.count)
    params = _execute(model, data, [phase])
    return model._with(replace(model._state, parameters=params, count=data.count, dataset=data.digest,
                               phases=(phase,), replay_required=True))


def replay(model, x, y=None):
    """Compare all parameters in Python. This cannot clear the Rattle replay requirement."""
    _check(model)
    require(model.schedule, "no training to replay")
    data = model._dataset(x, y)
    initial = Sequential(*model.widths, classifier=model.classifier, seed=model.seed, scale=model.scale)
    expected = _execute(initial, data, model.schedule)
    require(expected == model.parameters, "portable replay disagrees with the checkpoint")
    return True


def predict(model, x):
    """Compute predictions locally without the native inference executable."""
    _check(model)
    k = model.widths[0]
    packed = rows(x, k, model.scale)
    _budget(model, len(packed))
    scores = _forward(_decode(model), [struct.unpack(f"<{k}d", row) for row in packed])[-1]
    require(all(abs(v) <= BOUND for row in scores for v in row), "prediction outside the numeric domain")
    if model.classifier:
        return [max(range(len(row)), key=row.__getitem__) for row in scores]
    return scores
