#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure one batched matrix product and both seeded pullbacks on a CPU."""

import argparse
from hashlib import sha256
from itertools import permutations
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import sys
from time import perf_counter_ns

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import boros as b
from boros import runtime
from boros._graph import ordered
from boros.tensor import _join

SHAPE = (32, 8, 8, 16, 8)


def separate(x, y):
    # Former lowering of the same expression, using the current runtime.
    batch, heads, m, _, n = SHAPE
    return _join([x[i, j] @ y[i, j] for i in range(batch) for j in range(heads)],
                 (batch, heads, m, n))


def batched(x, y):
    return x @ y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new file for raw timings")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    rng = random.Random(961)
    batch, heads, m, k, n = SHAPE

    def sample(shape, grad=True):
        raw = [rng.uniform(-1, 1) for _ in range(math.prod(shape))]
        t = torch.tensor(raw).reshape(shape).requires_grad_(grad)
        return t, b.tensor(t.tolist(), requires_grad=grad)

    x, bx = sample((batch, heads, m, k))
    y, by = sample((batch, heads, k, n))
    seed, bs = sample((batch, heads, m, n), False)

    def measure(fn, a, c, g):
        a.grad = c.grad = None
        start = perf_counter_ns()
        z = fn(a, c)
        z.backward(g)
        duration = perf_counter_ns() - start
        return duration, (z, a.grad, c.grad)

    jobs = {
        "separate": (separate, bx, by, bs),
        "batched": (batched, bx, by, bs),
        "torch": (batched, x, y, seed),
    }
    layouts = {}
    for name, (op, *_) in list(jobs.items())[:2]:
        nodes = ordered([op(bx, by)._node], True)
        layouts[name] = {"nodes": len(nodes), "index_bytes": sum(len(t.offsets) for t in nodes)}
    _, reference = measure(*jobs["torch"])
    _, oracle = measure(*jobs["separate"])
    expected = tuple(t._node.read() for t in oracle)
    errors = {}
    for name, actual, ref in zip(("output", "left", "right"), oracle, reference, strict=True):
        error = (torch.tensor(actual.tolist()) - ref.detach()).abs().max().item()
        assert math.isfinite(error) and error < 1e-12
        errors[name] = error
    for _ in range(3):
        for job in jobs.values():
            measure(*job)
    rounds = []
    for _ in range(5):
        for order in permutations(jobs):
            times = {}
            for name in order:
                elapsed, actual = measure(*jobs[name])
                times[name] = elapsed
                if name == "torch":
                    assert all(torch.equal(a, e) for a, e in zip(actual, reference, strict=True))
                else:
                    assert tuple(t._node.read() for t in actual) == expected
            rounds.append({"order": list(order), "ns": times})
    medians = {key: statistics.median(r["ns"][key] for r in rounds) / 1e6 for key in jobs}
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    result = {
        "batch_heads_m_k_n": SHAPE, "dtype": "binary64", "seed": 961,
        "inputs_sha256": sha256(b"".join(t._node.read() for t in (bx, by, bs))).hexdigest(),
        "boros_outputs_sha256": sha256(b"".join(expected)).hexdigest(),
        "graph_sha256": sha256(runtime.executable("graph").read_bytes()).hexdigest(),
        "torch_max_abs_errors": errors, "cpu": cpu, "affinity": sorted(os.sched_getaffinity(0)),
        "torch": torch.__version__, "python": platform.python_version(), "boros": b.__version__,
        "layouts": layouts, "median_ms": medians, "rounds": rounds,
    }
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(layouts)
    print(errors)
    print(medians)
    print(f"Separate / batched median ratio: {medians['separate']/medians['batched']:.3f}")


if __name__ == "__main__":
    main()
