#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute the score and cotangent bytes with standard-library scalar loops."""

from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import random
import statistics
import struct

HERE = Path(__file__).resolve().parent
FILES = {
    "runtime.json": "e77cd893028499e745c3b3455c6985ce9483ed92e5274d1147154bcf6fdd0484",
    "results.json": "69f24557ed7614c54036625c0e1a26d275b22546101d684d1273706fb87ef84f",
    "batched.py": "4d89f698f9c5fa0bf4dc93b214ec21ffa97b88199e2ce194cd1165e95a4dc72c",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(*arrays):
    h = sha256()
    for a in arrays:
        h.update(struct.pack(f"<{len(a)}d", *a))
    return h.hexdigest()


def dot(left, right):
    total = 0.0
    for x, y in zip(left, right, strict=True):
        total += x*y
    return total


def check(data):
    names = ("separate", "batched", "torch")
    order = list(permutations(names))*5
    rows = data["rounds"]
    for r, expected in zip(rows, order, strict=True):
        require(tuple(r["order"]) == expected, "bad order")
        require(set(r["ns"]) == set(names), "missing method")
        require(all(type(t) is int and t > 0 for t in r["ns"].values()), "invalid time")
    for key in names:
        measured = statistics.median(r["ns"][key] for r in rows)/1e6
        require(measured == data["median_ms"][key], f"invalid {key} median")
    require(max(data["torch_max_abs_errors"].values()) < 1e-12, "reference mismatch")
    batch, heads, m, k, n = data["batch_heads_m_k_n"]
    count = batch*heads
    rng = random.Random(data["seed"])

    def sample(width):
        return [rng.uniform(-1, 1) for _ in range(count*width)]

    x, y, g = sample(m*k), sample(k*n), sample(m*n)
    require(digest(x, y, g) == data["inputs_sha256"], "invalid input digest")
    z, dx, dy = [], [], []
    for i in range(count):
        a = x[i*m*k:(i+1)*m*k]
        b = y[i*k*n:(i+1)*k*n]
        seed = g[i*m*n:(i+1)*m*n]
        for row in range(m):
            for col in range(n):
                z.append(dot(a[row*k:(row+1)*k], b[col::n]))
            for col in range(k):
                dx.append(dot(seed[row*n:(row+1)*n], b[col*n:(col+1)*n]))
        for row in range(k):
            for col in range(n):
                dy.append(dot(a[row::k], seed[col::n]))
    require(digest(z, dx, dy) == data["boros_outputs_sha256"], "computed product or gradient differs")
    print(f"All {len(z)+len(dx)+len(dy):,} binary64 values and {len(rows)} timing rounds match")


if __name__ == "__main__":
    for name, pin in FILES.items():
        require(sha256((HERE/name).read_bytes()).hexdigest() == pin, f"unexpected {name}")
    original = json.loads((HERE/"results.json").read_bytes())
    updated = json.loads((HERE/"runtime.json").read_bytes())
    for key in ("inputs_sha256", "boros_outputs_sha256", "graph_sha256", "layouts",
                "batch_heads_m_k_n", "torch", "cpu", "affinity", "python"):
        require(original[key] == updated[key], f"unexpected {key} change")
    check(original)
    check(updated)
