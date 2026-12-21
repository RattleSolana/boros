#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rebuild the Boros training output with scalar loops and audit the recorded samples."""

import argparse
from hashlib import sha256
from itertools import chain
import json
import math
from pathlib import Path
from statistics import median
import struct

from workload import CASES, HEADER, METHODS, RATE, SEED, STEPS, fixture, layout, orders

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "results.json"
EXPECTED = "2a2397d0b815197c4a37ca50f0af8d7c19da194c4e3e1b9cf04db6efb9729a9b"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def dot(a, b):
    total = 0.0
    for x, y in zip(a, b, strict=True):
        total += x*y
    return total


def total(values):
    # Keep the binary64 order on Python versions with compensated sum().
    value = 0.0
    for x in values:
        value += x
    return value


def update(batch, gradient, weights, bias):
    features = list(zip(*batch, strict=True))
    slopes = list(zip(*gradient, strict=True))
    w = [[value - RATE*dot(x, dy) for value, x in zip(row, features, strict=True)]
         for row, dy in zip(weights, slopes, strict=True)]
    b = [value - RATE*total(dy) for value, dy in zip(bias, slopes, strict=True)]
    return w, b


def scalar(shape, data):
    rows, _, _, outputs = shape
    tensors = []
    cursor = HEADER.size
    for dims in layout(shape):
        n = math.prod(dims)
        values = struct.unpack_from(f"<{n}d", data, cursor)
        cursor += 8*n
        if len(dims) == 2:
            width = dims[1]
            values = [values[i:i+width] for i in range(0, n, width)]
        tensors.append(values)
    x, y, w, bias, u, c = tensors
    history = []
    count = rows*outputs
    for _ in range(STEPS):
        h = [[max(0., dot(a, wi) + bi) for wi, bi in zip(w, bias, strict=True)] for a in x]
        errors = [[dot(z, ui) + ci - yi for ui, ci, yi in zip(u, c, target, strict=True)]
                  for z, target in zip(h, y, strict=True)]
        history.append(total(d*d for row in errors for d in row) / count)
        delta = [[2*d/count for d in row] for row in errors]
        columns = list(zip(*u, strict=True))
        dh = [[dot(grad, col) if v > 0 else 0.0 for col, v in zip(columns, z, strict=True)]
              for grad, z in zip(delta, h, strict=True)]
        u, c = update(h, delta, u, c)
        w, bias = update(x, dh, w, bias)
    final = list(chain(history, chain.from_iterable(w), bias, chain.from_iterable(u), c))
    return struct.pack(f"<{len(final)}d", *final)


def check_case(case, shape, blocks):
    require(tuple(case["batch_inputs_hidden_outputs"]) == shape, "shape mismatch")
    data = fixture(shape)
    require(digest(data) == case["fixture_sha256"], "fixture mismatch")
    params = sum(math.prod(dims) for dims in layout(shape)[2:])
    require(case["parameters"] == params and case["result_bytes"] == 8*(params + STEPS),
            "wrong number of parameters or losses")
    runs = case["rounds_ns"]
    for row, expected in zip(runs, orders()*blocks, strict=True):
        require([name for name, _ in row] == expected, "wrong timing order")
        require(all(type(t) is int and t > 0 for _, t in row), "invalid sample")
    measured = {name: median(dict(row)[name] for row in runs) for name in METHODS}
    require(case["median_ns"] == measured, "median mismatch")
    errors = case["max_abs_error_vs_numpy"]
    hashes = case["loss_and_parameter_sha256"]
    require(set(errors) == set(hashes) == set(METHODS) - {"replay_repeat", "replay_run"}, "missing training method")
    for name, pair in errors.items():
        require(set(pair) == {"loss", "parameter"} and all(0 <= v < 1e-10 for v in pair.values()),
                f"excessive {name} error")
    expected = digest(scalar(shape, data))
    require(all(value == expected for name, value in hashes.items() if name.startswith("boros_")),
            "scalar training mismatch")
    sizes = case["request_bytes"]
    # Both encodings use one initial table and 68 bytes per parameter and step.
    fixed = 18 + params*8 + 4*(4 + 68*STEPS)
    require(set(sizes) == {"run", "repeat"} and sizes["repeat"] > fixed and
            sizes["run"] - fixed == STEPS * (sizes["repeat"] - fixed), "wrong repeat encoding")
    requests = case["request_sha256"]
    require(requests.keys() == sizes.keys() and requests["run"] != requests["repeat"] and
            all(len(bytes.fromhex(s)) == 32 for s in requests.values()), "invalid request digests")
    print(f"{shape} matched {params:,} parameters, {STEPS} losses and {len(runs)} timing rounds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="?", default=ARCHIVE)
    args = parser.parse_args()
    raw = args.report.read_bytes()
    if args.report.resolve() == ARCHIVE:
        require(digest(raw) == EXPECTED, "archived report changed")
    if args.report.resolve() == HERE / "worker.json":
        require(digest(raw) == "86bb0442a352482505bf2ca719c66d5c729d04f2be9b8b6af8724478afff377e",
                "worker report changed")
    record = json.loads(raw)
    require(record["format"] == "boros-mlp-1" and record["dtype"] == "float64", "unexpected format")
    require(record["loss"] == "mean_squared_error" and record["optimizer"] == "SGD", "wrong job")
    require((record["lr"], record["seed"], record["updates"]) == (RATE, SEED, STEPS), "wrong setup")
    require(type(record["blocks"]) is int and 1 <= record["blocks"] <= 10, "wrong block count")
    threads = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "RAYON_NUM_THREADS", "CANDLE_NUM_THREADS")
    require(record["torch_interop"] == record["torch_intraop"] == 1 and
            record["threads"] == dict.fromkeys(threads, "1"), "wrong thread count")
    for path in ("workload.py", "measure.py", "candle/Cargo.toml", "candle/Cargo.lock", "candle/src/main.rs"):
        require(digest((HERE/path).read_bytes()) == record["source_sha256"]["benchmark/mlp/"+path],
                f"measurement source changed at {path}")
    require(set(record["cases"]) == set(CASES), "missing job")
    for name, shape in CASES.items():
        check_case(record["cases"][name], shape, record["blocks"])


if __name__ == "__main__":
    main()
