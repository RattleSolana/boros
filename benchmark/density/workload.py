# SPDX-License-Identifier: Apache-2.0
"""Fixed synthetic classification data for the MNIST training drivers."""

from pathlib import Path
import random
import struct
import sys
import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmark.mnist import measure as epoch
from boros_run.records import require

ROOT = epoch.ROOT
DENSITIES = (100, 50, 10)
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "RAYON_NUM_THREADS", "CANDLE_NUM_THREADS")
INITIAL = 12345
PIXELS, MASK, LABELS = 9101, 9102, 9103
BLOCK = 1 << 20
ROUNDS = 10
SETUP = {
    "format": "boros-density-1", "dataset": "synthetic", "rows": epoch.N,
    "widths": [epoch.K, epoch.HIDDEN, epoch.C], "parameters": epoch.SIZE,
    "dtype": "binary64", "scale": 255, "activation": "relu", "loss": "cross_entropy",
    "optimizer": "SGD", "lr": epoch.LR, "batch_size": epoch.BS, "epochs": 1,
    "updates": (epoch.N + epoch.BS - 1) // epoch.BS, "prepared_dataset": True,
    "seeds": {"initial": INITIAL, "shuffle": epoch.SEED, "amplitudes": PIXELS,
              "mask": MASK, "labels": LABELS},
    "warmups": 1, "rounds": ROUNDS, "methods": list(epoch.NAMES),
}


def sources():
    paths = epoch.source_files() + ["benchmark/density/" + name
                                    for name in ("measure.py", "workload.py", "audit.py")]
    return {name: epoch.sha((ROOT/name).read_bytes()) for name in paths}


def candle_crates():
    lock = tomllib.loads((ROOT/"benchmark/mnist/candle/Cargo.lock").read_text())
    return {p["name"]: p["version"] for p in lock["package"]
            if p["name"] in ("candle-core", "candle-nn")}


def draw(rng, size, reject):
    # Reject bytes outside the requested range to avoid modulo bias.
    data = rng.randbytes(size + size//32 + 64).translate(None, reject)
    while len(data) < size:
        data += rng.randbytes(size - len(data) + 64).translate(None, reject)
    return data[:size]


def pixels(percent, count):
    """Use the same amplitudes and nested Bernoulli masks in all cases."""
    require(percent in DENSITIES, "invalid feature density")
    amplitudes, ranks = random.Random(PIXELS), random.Random(MASK)
    cutoff = 250 * percent // 100
    table = bytes(255 if i < cutoff else 0 for i in range(256))
    for offset in range(0, count, BLOCK):
        n = min(count - offset, BLOCK)
        values = draw(amplitudes, n, b"\0")
        if percent < 100:
            mask = draw(ranks, n, bytes(range(250, 256))).translate(table)
            # AND whole blocks in C. Each mask byte is either 00 or ff.
            kept = int.from_bytes(values, "little") & int.from_bytes(mask, "little")
            values = kept.to_bytes(n, "little")
        yield values


def fixture(percent):
    images = b"".join(pixels(percent, epoch.N * epoch.K))
    labels = bytearray(range(epoch.C)) * (epoch.N // epoch.C)
    random.Random(LABELS).shuffle(labels)
    initial = epoch.Sequential(epoch.K, epoch.HIDDEN, epoch.C, classifier=True,
                               optimizer=epoch.optim.SGD(epoch.LR), loss="cross_entropy",
                               scale=255, seed=INITIAL)
    ids = epoch.order(epoch.N, 0, epoch.SEED)
    files = {"images.u8": images, "labels.u8": bytes(labels),
             "order.u16": struct.pack(f"<{epoch.N}H", *ids), "initial.f64": initial.state_bytes}
    return initial, ids, files


def describe(percent, files):
    images = files["images.u8"]
    return {"percent": percent, "nonzero": len(images) - images.count(0),
            "files": {name: epoch.sha(data) for name, data in files.items()}}
