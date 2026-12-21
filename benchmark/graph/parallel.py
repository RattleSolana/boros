#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure one 2-D product and both pullbacks at the same CPU budget."""

from argparse import ArgumentParser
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

from parallel_audit import JOBS, SEED, WARMUPS, CYCLES

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import boros as b
from boros import runtime
from boros_run.records import require, unique_write


def digest(*buffers):
    h = sha256()
    for buf in buffers:
        h.update(buf)
    return h.hexdigest()


def measure(shape, threads):
    import torch

    m, k, n = shape
    rng = random.Random(SEED)

    def sample(rows, cols, track=True):
        values = [rng.uniform(-1, 1) for _ in range(rows * cols)]
        ref = torch.tensor(values).view(rows, cols).requires_grad_(track)
        return b.tensor(ref.detach().numpy(), requires_grad=track), ref

    x, tx = sample(m, k)
    y, ty = sample(k, n)
    g, tg = sample(m, n, False)

    def step(left, right, seed):
        left.grad = right.grad = None
        start = perf_counter_ns()
        z = left @ right
        z.backward(seed)
        return perf_counter_ns() - start, (z, left.grad, right.grad)

    # Check every timed call against a serial worker, including both VJPs.
    with b.session(threads=1):
        _, serial = step(x, y, g)
    expected = tuple(t._node.read() for t in serial)
    _, reference = step(tx, ty, tg)
    errors = {}
    for name, value, control in zip(("output", "left", "right"), serial, reference, strict=True):
        error = (torch.from_numpy(value.numpy()) - control.detach()).abs().max().item()
        require(math.isfinite(error) and error < 1e-12, f"{name} differs from PyTorch")
        errors[name] = error
    jobs = {"boros": (x, y, g), "torch": (tx, ty, tg)}
    rounds = []
    with b.session(threads=threads):
        require(b.get_num_threads() == threads, "wrong Boros budget")
        for _ in range(WARMUPS):
            for args in jobs.values():
                step(*args)
        for order in list(permutations(jobs)) * CYCLES:
            times = {}
            for name in order:
                times[name], output = step(*jobs[name])
                if name == "boros":
                    require(tuple(t._node.read() for t in output) == expected,
                            "Boros differs from a one-thread run")
                else:
                    require(all(torch.equal(t, r) for t, r in zip(output, reference, strict=True)),
                            "PyTorch output changed")
                del output
            rounds.append({"order": order, "ns": times})
    medians = {key: median(r["ns"][key] for r in rounds) / 1e6 for key in jobs}
    print(shape, threads, medians, flush=True)
    return {
        "batch_heads_m_k_n": (1, 1, *shape), "seed": SEED,
        "inputs_sha256": digest(*(t._node.read() for t in (x, y, g))),
        "boros_outputs_sha256": digest(*expected), "torch_max_abs_errors": errors,
        "median_ms": medians, "rounds": rounds,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new output file")
    parser.add_argument("--cpus", required=True, nargs="+", type=int,
                        help="one CPU or two CPUs on different physical cores")
    args = parser.parse_args()
    require(not args.output.exists(), "choose a new output file")
    cpus = sorted(set(args.cpus))
    threads = len(cpus)
    require(threads == len(args.cpus) and threads in (1, 2), "expected one or two distinct CPUs")
    os.sched_setaffinity(0, set(cpus))
    require(os.sched_getaffinity(0) == set(cpus), "CPU unavailable")
    siblings = [(Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
                 .read_text().strip()) for c in cpus]
    require(len(set(siblings)) == threads, "use different physical cores")
    os.environ.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
                      OPENBLAS_NUM_THREADS="1", OMP_WAIT_POLICY="PASSIVE")
    import torch
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    require(torch.get_num_threads() == threads and torch.get_num_interop_threads() == 1,
            "wrong PyTorch budget")
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    result = {
        "format": "boros-graph-products-1", "warmups": WARMUPS, "dtype": "binary64",
        "python": platform.python_version(), "cpu": cpu, "affinity": cpus, "siblings": siblings,
        "boros": b.__version__, "torch": torch.__version__, "mkl": torch.backends.mkl.is_available(),
        "torch_threads": torch.get_num_threads(), "torch_interop": torch.get_num_interop_threads(),
        "boros_threads": threads, "omp_wait_policy": os.environ["OMP_WAIT_POLICY"],
        "program": digest(runtime.executable("graph_session").read_bytes()),
        "driver": digest(Path(__file__).read_bytes()),
        "cases": [measure(shape, threads) for shape in JOBS],
    }
    unique_write(args.output, (json.dumps(result, allow_nan=False, separators=(",", ":"))+"\n").encode())


if __name__ == "__main__":
    main()
