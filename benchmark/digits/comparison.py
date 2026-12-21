# SPDX-License-Identifier: Apache-2.0
"""Shared file checks and independent scalar evaluation. Standard library only."""

from collections import Counter
import hashlib
import math
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEQ = ROOT / "examples/sequential_fit"
sys.path.insert(0, str(ROOT / "check"))
import classify

METHODS = ("fit", "tape", "manual", "autograd", "replay")
TRAINERS = METHODS[:-1]
FILES = {
    "train.csv": "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
    "test.csv": "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8",
    "digits.bin": "106a4b1d3334ce559b1f8cb2345d3bcae81428569ce0af3e7f8bac6222c690d5",
}
REQUESTS = {
    "fit": (271710828, "de7bd2210a9d91008841dcefd336807063cb6f0c389cd1926b000484ca505658"),
    "replay": (271749328, "30c926171cec6827a01da7f962a01b27ff8a6a288dfd4984d1d72d2b8e0d130e"),
}
THREADS = dict.fromkeys((
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS",
), "1")
ENVELOPE = struct.pack("<8sI", b"BOROSDG1", 120)
RECIPE = {
    "architecture": [64, 64, 10],
    "activation": "ReLU",
    "dtype": "binary64",
    "loss": "summed squared error",
    "optimizer": "SGD",
    "base_rate": 0.0625,
    "train_rows": 3823,
    "test_rows": 1797,
    "epochs": 120,
    "batch_rows": [64] * 59 + [47],
    "updates": 7200,
    "parameters": 4810,
    "parameter_atol": 1e-11,
    "score_atol": 1e-10,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def files(demo, trainer, verifier):
    data = {name: sha(demo / name) for name in FILES}
    require(data == FILES, "Use the official splits and the published 120-epoch model")
    data["classify"] = sha(demo / "classify")
    for name, path in (("train_net", trainer), ("verify_net", verifier)):
        data[name] = sha(path)
        require(data[name] == (SEQ / name / "verdict.sha256").read_text().strip(),
                f"Unexpected {name} executable. Check the pinned verdict.")
    return data


def sources():
    paths = [
        ROOT / path for path in (
            "RATTLE_REVISION", "RATTLE_COMPILER.sha256", ".bazelversion",
            "MODULE.bazel", "MODULE.bazel.lock", "scripts/check-rattle.sh",
            "scripts/build-crate.sh", "examples/classify/build.sh", "examples/classify/demo.py",
            "check/classify.py",
        )
    ]
    paths.extend([SEQ / "digits.py", HERE / "run.py", HERE / "comparison.py"])
    for folder in (
        ROOT / "rattle/boros", ROOT / "rattle/checkpoint", ROOT / "rattle/linalg", ROOT / "rattle/backward",
        ROOT / "rattle/sequential", ROOT / "rattle/kernel/src", ROOT / "rattle/nn/src", ROOT / "examples/classify/src",
        SEQ / "net_packet", SEQ / "train_net", SEQ / "verify_net",
    ):
        paths.extend(
            p for p in folder.rglob("*")
            if p.suffix in (".rt", ".antt") or p.name in ("BUILD.bazel", "verdict.sha256")
        )
    return {str(path.relative_to(ROOT)): sha(path) for path in sorted(paths)}


def error_counts(values, baseline, tolerance):
    # Binary64 error frequencies let the offline audit reconstruct RMS, maxima
    # and exact counts without publishing weights or held-out examples.
    counts = Counter()
    for a, b in zip(values, baseline, strict=True):
        delta = abs(a - b)
        require(math.isfinite(delta) and delta <= tolerance, "numerical mismatch")
        counts[delta] += 1
    return {str(key): counts[key] for key in sorted(counts)}


def flatten(model):
    return [x for layer in model for tensor in layer for x in tensor]


def predictions(scores):
    return bytes(max(range(10), key=row.__getitem__) for row in scores)


def analyze(demo, out):
    """Read every weight and run scalar inference on each held-out row."""
    for path, expected in FILES.items():
        require(sha(demo / path) == expected, f"unexpected {path}")
    reference = (demo / "digits.bin").read_bytes()
    for name in ("fit", "tape"):
        require((out / f"{name}.bin").read_bytes() == reference, f"{name} checkpoint changed")
    rows = [list(map(int, row.split(","))) for row in (demo / "test.csv").read_text().splitlines()]
    baseline = classify.read_model(demo / "digits.bin", 120)

    def scores(model):
        return [classify.infer(row[:-1], model)[1] for row in rows]

    expected = scores(baseline)
    labels = predictions(expected)
    matrix = [[0] * 10 for _ in range(10)]
    for row, guess in zip(rows, labels, strict=True):
        matrix[row[-1]][guess] += 1
    require(sum(matrix[k][k] for k in range(10)) == 1732, "incorrect held-out accuracy")

    errors = {}
    for name in ("manual", "autograd"):
        model = classify.read_model(out / f"{name}.bin", 120)
        actual = scores(model)
        require(predictions(actual) == labels, f"{name} predicted a different test label")
        errors[name] = {
            "parameters": error_counts(flatten(model), flatten(baseline), RECIPE["parameter_atol"]),
            "scores": error_counts(
                (v for row in actual for v in row),
                (v for row in expected for v in row),
                RECIPE["score_atol"],
            ),
        }
    return {
        "confusion": matrix,
        "labels_sha256": hashlib.sha256(labels).hexdigest(),
        "absolute_errors": errors,
    }
