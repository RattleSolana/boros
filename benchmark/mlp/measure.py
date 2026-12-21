#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU f64 training on one repeated regression batch, with a separate replay clock."""

import argparse
from contextlib import contextmanager
from contextvars import copy_context
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import tomllib

from workload import CASES, HEADER, METHODS, RATE, SEED, STEPS, fixture, layout, orders

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import boros as b
from boros import runtime
from boros_run.records import require, unique_write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WARMUPS = 2
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS",
               "CANDLE_NUM_THREADS")


def digest(data):
    return sha256(data).hexdigest()


def tensors(shape, data):
    import numpy as np

    values = np.frombuffer(data, dtype="<f8", offset=HEADER.size).copy()
    result = []
    for dims in layout(shape):
        n = math.prod(dims)
        result.append(values[:n].reshape(dims))
        values = values[n:]
    require(not len(values), "unexpected fixture suffix")
    return result


def reference(arrays):
    """Independent NumPy gradient for correctness only, outside every timer."""
    import numpy as np

    x, y, w, bias, u, c = (a.copy() for a in arrays)
    history = []
    for _ in range(STEPS):
        h = np.maximum(0., x @ w.T + bias)
        residual = h @ u.T + c - y
        history.append(np.mean(residual**2))
        delta = residual * (2 / y.size)
        dh = (delta @ u) * (h > 0)
        u -= RATE * (delta.T @ h)
        c -= RATE * delta.sum(0)
        w -= RATE * (dh.T @ x)
        bias -= RATE * dh.sum(0)
    return np.concatenate([history, w.ravel(), bias, u.ravel(), c])


def trainer(lib, shape, arrays, *, closed=None):
    _, inputs, hidden, outputs = shape
    x, y, *initial = [lib.from_numpy(a) for a in arrays]
    criterion = lib.nn.MSELoss()

    def run():
        model = lib.nn.Sequential(lib.nn.Linear(inputs, hidden), lib.nn.ReLU(),
                                  lib.nn.Linear(hidden, outputs))
        with lib.no_grad():
            for p, value in zip(model.parameters(), initial, strict=True):
                p.copy_(value)
        opt = lib.optim.SGD(model.parameters(), lr=RATE)
        trace = None
        start = perf_counter_ns()
        if closed:
            # Repeated data allows constructing the symbolic loss once. Each
            # execution binds the updated parameters before evaluating it.
            objective = criterion(model(x), y)
            if closed == "repeat":
                trace = opt.run(objective, repeat=STEPS)
            else:
                trace = opt.run([objective] * STEPS)
            history = trace.losses
        else:
            history = []
            for _ in range(STEPS):
                opt.zero_grad(set_to_none=True)
                objective = criterion(model(x), y)
                objective.backward()
                opt.step()
                history.append(objective.item())
        elapsed = perf_counter_ns() - start
        params = b"".join(p.detach().numpy().tobytes() for p in model.parameters())
        return elapsed, struct.pack(f"<{STEPS}d", *history) + params, trace

    return run


@contextmanager
def candle(binary, path, size):
    process = subprocess.Popen([binary, path], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        def run():
            process.stdin.write(b"train\n")
            process.stdin.flush()
            raw = process.stdout.read(16 + size)
            require(len(raw) == 16 + size, "incomplete Candle response")
            return int.from_bytes(raw[:16], "little"), raw[16:], None
        yield run, process.pid
    finally:
        process.stdin.close()
        process.stdout.close()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    require(process.returncode == 0, "Candle worker failed")


def measure(shape, binary, blocks, path):
    import numpy as np
    import torch

    data = fixture(shape)
    path.write_bytes(data)
    arrays = tensors(shape, data)
    oracle = reference(arrays)
    hashes, errors, traces, requests = {}, {}, {}, {}
    isolated = copy_context()
    step = trainer(b, shape, arrays)
    with candle(binary, path, oracle.nbytes) as (worker, pid), b.session():
        methods = {"torch": trainer(torch, shape, arrays), "candle": worker,
                   "boros_step": lambda: isolated.run(step), "boros_session": step,
                   "boros_run": trainer(b, shape, arrays, closed="run"),
                   "boros_repeat": trainer(b, shape, arrays, closed="repeat")}
        # An untimed correctness pass precedes all warmups and establishes
        # deterministic output hashes for every loss and every final parameter.
        for name, train in methods.items():
            _, output, trace = train()
            actual = np.frombuffer(output, dtype="<f8")
            np.testing.assert_allclose(actual, oracle, rtol=1e-11, atol=1e-12, equal_nan=False)
            error = np.abs(actual - oracle)
            errors[name] = {"loss": float(error[:STEPS].max()), "parameter": float(error[STEPS:].max())}
            hashes[name] = digest(output)
            if trace is not None:
                require(trace.result == output, "graph result differs from model and loss history")
                kind = name.removeprefix("boros_")
                traces[kind] = trace
                requests[kind] = trace.request_sha256
                trace.verify(request_sha256=requests[kind])
                changed = trace.result[:-1] + bytes([trace.result[-1] ^ 1])
                difference = trace.difference(changed)
                require(difference is not None and difference.offset == len(changed) - 1,
                        "replay missed a changed parameter byte")
        require(len({h for key, h in hashes.items() if key.startswith("boros_")}) == 1,
                "Boros training paths differ")

        def sample(name):
            if name.startswith("replay_"):
                kind = name.removeprefix("replay_")
                start = perf_counter_ns()
                traces[kind].verify(request_sha256=requests[kind])
                return perf_counter_ns() - start
            ns, output, trace = methods[name]()
            require(digest(output) == hashes[name], f"{name} output changed")
            if trace is not None:
                require(trace == traces[name.removeprefix("boros_")], "graph request or result changed")
            return ns

        for _ in range(WARMUPS):
            for name in METHODS:
                sample(name)
        affinity = os.sched_getaffinity(0)
        require(len(affinity) == 1 and os.sched_getaffinity(pid) == affinity, "wrong worker affinity")
        rounds = []
        for order in orders() * blocks:
            rounds.append([[name, sample(name)] for name in order])

    medians = {name: median(dict(row)[name] for row in rounds) for name in METHODS}
    return {"batch_inputs_hidden_outputs": list(shape), "fixture_sha256": digest(data),
            "loss_and_parameter_sha256": hashes, "max_abs_error_vs_numpy": errors,
            "first_last_pre_update_mse": [float(oracle[0]), float(oracle[STEPS-1])],
            "parameters": len(oracle) - STEPS, "request_sha256": requests,
            "request_bytes": {k: len(v.request) for k, v in traces.items()},
            "result_bytes": len(traces["run"].result),
            "median_ns": medians, "rounds_ns": rounds}


def metadata(args):
    import numpy as np
    import torch

    lock = tomllib.loads((HERE/"candle/Cargo.lock").read_text())
    versions = {p["name"]: p["version"] for p in lock["package"]
                if p["name"] in ("candle-core", "candle-nn")}
    host = Path("/proc/cpuinfo").read_text().splitlines()
    cpu = next(line.split(":", 1)[1].strip() for line in host if line.startswith("model name"))
    paths = [HERE/name for name in ("workload.py", "measure.py", "candle/Cargo.toml",
                                    "candle/Cargo.lock", "candle/src/main.rs")]
    for package in ("boros", "boros_run"):
        paths.extend(sorted((ROOT/package).rglob("*.py")))
    cpu_dir = Path(f"/sys/devices/system/cpu/cpu{args.cpu}")
    governor = cpu_dir / "cpufreq/scaling_governor"
    siblings = cpu_dir / "topology/thread_siblings_list"
    return {
        "governor": governor.read_text().strip() if governor.exists() else None,
        "smt_siblings": siblings.read_text().strip() if siblings.exists() else None,
        "format": "boros-mlp-1", "cpu": cpu, "logical_cpu": args.cpu,
        "system": f"{platform.system()} {platform.release()} {platform.machine()}",
        "python": platform.python_version(), "boros": b.__version__, "numpy": np.__version__,
        "torch": torch.__version__, "torch_mkl": torch.backends.mkl.is_available(),
        "torch_intraop": torch.get_num_threads(), "torch_interop": torch.get_num_interop_threads(),
        "threads": {k: os.environ[k] for k in THREAD_VARS},
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "crates": versions, "candle_binary_sha256": digest(args.candle.read_bytes()),
        "program_sha256": {p: digest(runtime.executable(p).read_bytes())
                           for p in ("graph", "graph_session", "graph_train")},
        "source_sha256": {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in paths},
        "dtype": "float64", "optimizer": "SGD", "loss": "mean_squared_error", "seed": SEED,
        "lr": RATE, "updates": STEPS, "warmups": WARMUPS, "blocks": args.blocks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candle", required=True, type=Path, help="release Candle worker")
    parser.add_argument("--cpu", required=True, type=int, help="one available logical CPU")
    parser.add_argument("--blocks", default=4, type=int, choices=range(1, 11))
    parser.add_argument("--out", required=True, type=Path, help="new JSON file")
    args = parser.parse_args()
    require(not args.out.exists(), "choose a new output filename")
    for key in THREAD_VARS:
        require(os.environ.get(key) == "1", f"set {key}=1")
    require(os.environ.get("CANDLE_CPU_AFFINITY", "0") == "0", "disable Candle thread repinning")
    os.sched_setaffinity(0, {args.cpu})
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "expected one thread")
    result = metadata(args)
    result["cases"] = {}
    with TemporaryDirectory(prefix="boros-mlp-") as folder:
        for name, shape in CASES.items():
            case = measure(shape, args.candle, args.blocks, Path(folder)/name)
            result["cases"][name] = case
            print(f"{name} {shape}, {len(case['rounds_ns'])} rounds", flush=True)
            for method, ns in case["median_ns"].items():
                print(f"  {method:12} {ns/1e6:9.4f} ms", flush=True)
            print(case["max_abs_error_vs_numpy"], flush=True)
    unique_write(args.out, (json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n").encode())


if __name__ == "__main__":
    main()
