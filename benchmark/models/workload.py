# SPDX-License-Identifier: Apache-2.0
"""The first eight shuffled minibatches of the CNN and reversal examples."""

from hashlib import sha256
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from boros_run.records import digest
from examples.cnn import train as cnn
from examples.sequence import reverse as seq

ROOT = Path(__file__).resolve().parents[2]
UPDATES = 8
METHODS = ("boros_step", "boros_run", "torch", "torch_fused")
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
ATOL = 1e-10
CASES = {
    "cnn": {
        "batch_size": cnn.BATCH, "parameters": 3818, "train_rows": 3823,
        "seed": cnn.SEED, "shuffle_seed": cnn.SHUFFLE, "max_grad_norm": None,
        "adamw": {"lr": .008, "betas": [.9, .999], "weight_decay": .005, "eps": 1e-8},
        "probe_shape": [cnn.BATCH, 10], "archive_sha256": cnn.ARCHIVE,
    },
    "sequence": {
        "batch_size": seq.BATCH, "parameters": 18218, "train_rows": seq.TRAIN,
        "seed": seq.SEED, "shuffle_seed": 94, "max_grad_norm": 1.,
        "adamw": {"lr": .004, "betas": [.9, .98], "weight_decay": .01, "eps": 1e-8},
        "probe_shape": [seq.BATCH, 2*seq.LENGTH, 10],
    },
}
SETUP = {
    "format": "boros-models-1", "dtype": "float64", "updates": UPDATES,
    "loss": "mean cross_entropy", "ignore_index": -100, "dropout": 0.,
    "methods": list(METHODS), "absolute_tolerance": ATOL, "cases": CASES,
}


def orders(blocks):
    """Counterbalance position and immediate predecessor in each four-round block."""
    return [[METHODS[(i+j) % 4] for j in (0, 1, -1, 2)] for i in range(4)] * blocks


def sources():
    paths = ["benchmark/models/" + k for k in ("workload.py", "measure.py", "audit.py")]
    paths += ["examples/" + k for k in ("cnn/train.py", "classify/demo.py", "sequence/reverse.py",
                                        "graph_train/replay.py")]
    result = {k: digest((ROOT/k).read_bytes()) for k in paths}
    package = sha256()
    for path in sorted((ROOT/"boros").rglob("*.py")):
        package.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        package.update(sha256(path.read_bytes()).digest())
    return dict(result, boros_python=package.hexdigest())


def report(name, case):
    from statistics import median

    rows = case["rounds_ns"]
    print(f"{name}   {UPDATES} updates   {len(rows)} rounds   verified exact replay")
    batch = CASES[name]["batch_size"]
    for method in METHODS:
        error = max(*case["max_absolute_error"][method].values(),
                    *case["step_max_absolute_error"].get(method, ()))
        print(f"  {method:12}  max error {error:.4g}", end="")
        if rows:
            ns = median(row[method] for row in rows)
            print(f"   {ns/UPDATES/1e6:9.3f} ms/batch   {batch*UPDATES*1e9/ns:10,.1f} examples/s", end="")
        print()
