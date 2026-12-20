# SPDX-License-Identifier: Apache-2.0
"""Choose discrete labels and count matches with the checked CLS1 program."""

from pathlib import Path
import os
import struct

from boros_run.execution import _Pinned
from boros_run.records import require
from . import runtime
from .data import number, rows

TARGET = Path("examples/classify_net")


def executable():
    runtime.check_host()
    location = runtime.ROOT / "runtime"
    if os.environ.get("BOROS_BIN_DIR"):
        location = Path(os.environ["BOROS_BIN_DIR"])
    elif not location.is_dir():
        location = runtime.ROOT / "bazel-bin" / TARGET
    path = location / "classify_net"
    require(path.is_file() and os.access(path, os.X_OK),
            'classify_net unavailable. Run sh scripts/build-runtime.sh "$RATTLE" first')
    return _Pinned(path, TARGET, "classify_net").path


def _references(values, count, width):
    labels = bytearray()
    for i, value in enumerate(values):
        require(i < count, "too many reference labels")
        label = number("class label", value, 0, width - 1)
        require(label.is_integer(), "expected an integer class label")
        labels.append(int(label))
    require(len(labels) == count, "expected one reference label per row")
    return bytes(labels)


def _run(model, x, y):
    require(model.classifier, "expected a classifier")
    if model._wide:
        from .wide import predict
        return predict(model, x, 3 if y is None else 4, y)
    k, n = model.widths[0], model.widths[-1]
    features = rows(x, k, model.scale)
    refs = b"" if y is None else _references(y, len(features), n)
    binary = executable()
    result = []
    total = 0
    for start in range(0, len(features), 64):
        batch = features[start:start+64]
        targets = refs[start:start+64]
        header = struct.pack("<4s4B", b"CLS1", len(model.widths) - 1, len(batch), k, len(targets))
        packet = header + targets + b"".join(batch) + model.parameters
        response = runtime.invoke(binary, packet)
        require(len(response) == len(batch) + bool(targets), "wrong classification output size")
        labels = response[:len(batch)]
        require(max(labels) < n, "invalid classification label")
        result.extend(labels)
        if targets:
            count = response[-1]
            require(count == sum(a == b for a, b in zip(labels, targets, strict=True)),
                    "unexpected number of correct labels")
            total += count
    return result, total


def classify(model, x):
    """Return the first highest-scoring class of each row."""
    return _run(model, x, None)[0]


def assess(model, x, y):
    """Measure classification accuracy. The host totals the checked batch counts."""
    require(y is not None, "reference labels required")
    labels, correct = _run(model, x, y)
    return {"rows": len(labels), "correct": correct, "accuracy": correct / len(labels)}
