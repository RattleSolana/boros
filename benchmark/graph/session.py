#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Time both matrix pullbacks through the ordinary, session and PyTorch APIs."""

import argparse
from contextvars import copy_context
from hashlib import sha256
from itertools import permutations
import json
import math
import os
from pathlib import Path
import platform
import random
from statistics import median
import sys
from time import perf_counter_ns

from batched import SHAPE

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import boros as b
from boros import runtime
from boros_run.records import require, unique_write

SEED = 961
JOBS = ((1, 1, 8, 16, 8), SHAPE, (2, 2, 64, 128, 128), (1, 1, 256, 256, 256),
        (1, 1, 512, 512, 512), (1, 1, 1024, 1024, 1024))
WARMUPS = 3


def measure(shape):
    rng = random.Random(SEED)
    batch, heads, m, k, n = shape

    def sample(rows, cols, track=True):
        dims = (batch, heads, rows, cols)
        values = [rng.uniform(-1, 1) for _ in range(math.prod(dims))]
        ref = torch.tensor(values).reshape(dims).requires_grad_(track)
        return b.tensor(ref.detach().numpy(), requires_grad=track), ref

    x, tx = sample(m, k)
    y, ty = sample(k, n)
    g, tg = sample(m, n, False)

    def run(a, c, seed):
        a.grad = c.grad = None
        start = perf_counter_ns()
        z = a @ c
        z.backward(seed)
        return perf_counter_ns() - start, (z, a.grad, c.grad)

    _, reference = run(tx, ty, tg)
    _, original = run(x, y, g)
    expected = tuple(t._node.read() for t in original)
    errors = {}
    for name, tensor, control in zip(("output", "left", "right"), original, reference, strict=True):
        error = (torch.from_numpy(tensor.numpy()) - control.detach()).abs().max().item()
        require(math.isfinite(error) and error < 1e-12, f"{name} disagrees with PyTorch")
        errors[name] = error

    fresh = copy_context()
    jobs = {"isolated": lambda: fresh.run(run, x, y, g),
            "session": lambda: run(x, y, g), "torch": lambda: run(tx, ty, tg)}
    rounds = []
    with b.session():
        for _ in range(WARMUPS):
            for job in jobs.values():
                job()
        for order in list(permutations(jobs))*5:
            times = {}
            for name in order:
                times[name], output = jobs[name]()
                if name == "torch":
                    require(all(torch.equal(t, r) for t, r in zip(output, reference, strict=True)),
                            "PyTorch output changed")
                else:
                    require(tuple(t._node.read() for t in output) == expected, "Boros bytes changed")
            rounds.append({"order": order, "ns": times})
    medians = {key: median(r["ns"][key] for r in rounds)/1e6 for key in jobs}
    print(shape, medians, flush=True)
    return {"batch_heads_m_k_n": shape, "seed": SEED,
            "inputs_sha256": sha256(b"".join(t._node.read() for t in (x, y, g))).hexdigest(),
            "boros_outputs_sha256": sha256(b"".join(expected)).hexdigest(),
            "torch_max_abs_errors": errors, "median_ms": medians, "rounds": rounds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new file for raw timings")
    parser.add_argument("--cpu", required=True, type=int, help="one available logical CPU")
    args = parser.parse_args()
    require(not args.output.exists(), "choose a new output filename")
    os.sched_setaffinity(0, {args.cpu})
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "expected one thread")
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    output = {
        "format": "boros-graph-session-1", "warmups": WARMUPS, "dtype": "binary64",
        "python": platform.python_version(), "cpu": cpu, "affinity": sorted(os.sched_getaffinity(0)),
        "boros": b.__version__, "torch": torch.__version__, "mkl": torch.backends.mkl.is_available(),
        "torch_threads": torch.get_num_threads(), "torch_interop": torch.get_num_interop_threads(),
        "programs": {k: sha256(runtime.executable(k).read_bytes()).hexdigest()
                     for k in ("graph", "graph_session")},
        "driver": sha256(Path(__file__).read_bytes()).hexdigest(),
        "cases": [measure(shape) for shape in JOBS],
    }
    unique_write(args.output, (json.dumps(output, allow_nan=False, separators=(",", ":"))+"\n").encode())


if __name__ == "__main__":
    main()
