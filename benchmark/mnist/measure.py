#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One shuffled MNIST epoch, binary64 cross-entropy and SGD on one CPU thread."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import statistics
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from boros import Sequential, __version__, optim, runtime, wide
from boros.data import Dataset, Phase, order
from boros.datasets import mnist
from boros_run.records import require, unique_write

N = 60_000
K, HIDDEN, C = 784, 128, 10
SIZE = (K+1)*HIDDEN + (HIDDEN+1)*C
BS = 128
LR = 0.1
SEED = 1709
NAMES = ("boros", "torch", "candle", "boros_packet", "torch_explicit")


def sequence(i):
    # Ten rows of a balanced Latin square. Each method appears twice per position.
    offsets = [0, 1, 4, 2, 3]
    row = [NAMES[(i+j) % 5] for j in offsets]
    return row if i < 5 else row[::-1]


def sha(data):
    return sha256(data).hexdigest()


def source_files():
    return ["benchmark/mnist/" + name for name in
            ["measure.py", "candle/Cargo.toml", "candle/Cargo.lock", "candle/src/main.rs"]] + [
        "boros/" + name for name in
        ["data.py", "datasets.py", "network.py", "optim.py", "runtime.py", "wide.py",
         "_transport.py", "_version.py"]
    ]


def report(result):
    rounds = result["rounds"]
    ns = {name: [r[name] for r in rounds] for name in NAMES}
    median = {name: statistics.median(values) for name, values in ns.items()}
    for name in NAMES:
        print(f"{name:15} {median[name]/1e6:10.3f} ms   {N*1e9/median[name]:10,.0f} rows/s")
    for name in ("torch", "candle", "torch_explicit"):
        pairs = list(zip(ns["boros"], ns[name], strict=True))
        wins = sum(a < b for a, b in pairs)
        target = sum(3*a <= 2*b for a, b in pairs)
        ratio = median[name] / median["boros"]
        print(f"Boros API throughput vs {name} {ratio:.4f}x, ahead {wins}/{len(pairs)}, "
              f"at least 1.5x {target}/{len(pairs)}")


def torch_runs(images, labels, ids, initial):
    import numpy as np
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    x = torch.from_numpy(np.frombuffer(images, dtype="u1").reshape(N, K).astype("float64") / 255.)
    y = torch.from_numpy(np.frombuffer(labels, dtype="u1").astype("int64"))
    batches = torch.tensor(ids, dtype=torch.long).split(BS)
    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "expected one thread")
    raw = torch.from_numpy(np.frombuffer(initial, dtype="<f8").copy())
    w, b, u, c = raw.split([K*HIDDEN, HIDDEN, HIDDEN*C, C])
    start = w.view(K, HIDDEN).T.contiguous(), b, u.view(HIDDEN, C).T.contiguous(), c

    def serialize(weights):
        return b"".join((p.T if p.ndim == 2 else p).detach().contiguous().numpy().tobytes()
                        for p in weights)

    def autograd():
        model = nn.Sequential(nn.Linear(K, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, C)).double()
        for p, v in zip(model.parameters(), start, strict=True):
            p.detach().copy_(v)
        optimizer = torch.optim.SGD(model.parameters(), lr=LR)
        loss_fn = nn.CrossEntropyLoss()
        tic = time.perf_counter_ns()
        for idx in batches:
            features = x.index_select(0, idx)
            targets = y.index_select(0, idx)
            optimizer.zero_grad(set_to_none=True)
            objective = loss_fn(model(features), targets)
            objective.backward()
            optimizer.step()
        elapsed = time.perf_counter_ns() - tic
        return elapsed, serialize(model.parameters())

    @torch.no_grad()
    def explicit():
        # A separate tuned control. This computes the CE gradient directly.
        w, b, u, c = [v.clone() for v in start]
        tic = time.perf_counter_ns()
        for idx in batches:
            features = x.index_select(0, idx)
            targets = y.index_select(0, idx)
            z = torch.addmm(b, features, w.T).relu_()
            delta = torch.addmm(c, z, u.T).softmax(dim=1)
            delta.scatter_add_(1, targets[:, None], -torch.ones((len(idx), 1), dtype=torch.float64))
            grad = (delta @ u).masked_fill_(z <= 0, 0)
            rate = -LR / len(idx)
            u.addmm_(delta.T, z, alpha=rate)
            c.add_(delta.sum(0), alpha=rate)
            w.addmm_(grad.T, features, alpha=rate)
            b.add_(grad.sum(0), alpha=rate)
        elapsed = time.perf_counter_ns() - tic
        return elapsed, serialize((w, b, u, c))

    return autograd, explicit


@contextmanager
def candle_run(binary, fixture):
    process = subprocess.Popen([binary, fixture], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        def epoch():
            process.stdin.write(b"epoch\n")
            process.stdin.flush()
            raw = process.stdout.read(16+SIZE*8)
            require(len(raw) == 16+SIZE*8, "incomplete Candle result")
            return int.from_bytes(raw[:16], "little"), raw[16:]
        yield epoch
    finally:
        process.stdin.close()
        process.stdout.close()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    require(process.returncode == 0, "Candle process failed")


def boros_runs(net, x, y, *, reuse=False):
    data = net.prepare(x, y) if reuse else Dataset(x, y, net)
    inputs = (data,) if reuse else (x, y)
    phase = Phase(1, LR, BS, SEED)
    [(table, steps, count, rows)] = wide._chunks(net, data, [phase], 0, 0, False, False)
    packet = wide.HEADER.pack(b"DTR2", 2, 0, 1, 1, K, C, count, rows)
    packet += wide._framed(net.state_bytes, net.widths, 0) + table + steps
    binary = runtime.executable("dense_net")

    def api():
        tic = time.perf_counter_ns()
        final = net.fit(*inputs, batch_size=BS, shuffle_seed=SEED)
        elapsed = time.perf_counter_ns() - tic
        return elapsed, final.state_bytes

    def prepared():
        tic = time.perf_counter_ns()
        state = runtime.invoke(binary, packet)
        elapsed = time.perf_counter_ns() - tic
        return elapsed, state

    return api, prepared, sha(packet)


def run(args, fixture):
    require(os.environ.get("RAYON_NUM_THREADS") == "1", "set RAYON_NUM_THREADS=1")
    os.sched_setaffinity(0, {args.cpu})
    import numpy as np
    import torch
    x, y = mnist(args.data)
    initial = Sequential(K, HIDDEN, C, classifier=True, optimizer=optim.SGD(LR),
                         loss="cross_entropy", scale=255, seed=12345)
    ids = order(N, 0, SEED)
    packed = struct.pack(f"<{N}H", *ids)
    require(runtime.permutation(N, 1, SEED) == packed, "independent permutation differs")
    files = {"images.u8": x, "labels.u8": y, "order.u16": packed, "initial.f64": initial.state_bytes}
    for name, raw in files.items():
        (fixture/name).write_bytes(raw)
    train, prepared, packet = boros_runs(initial, x, y, reuse=args.reuse)
    autograd, explicit = torch_runs(x, y, ids, initial.state_bytes)
    result = {
        "rows": N, "widths": [K, HIDDEN, C], "batch_size": BS, "steps": 469, "lr": "0.1",
        "dtype": "binary64", "seed": 12345, "shuffle_seed": SEED, "loss": "cross_entropy",
        "cpu": next(row.split(":", 1)[1].strip() for row in Path("/proc/cpuinfo").read_text().splitlines()
                    if row.startswith("model name")), "logical_cpu": args.cpu,
        "boros": __version__, "threads": 1,
        "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
        "torch_mkl": torch.backends.mkl.is_available(), "candle": "0.11.1",
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "candle_sha256": sha(args.candle.read_bytes()), "packet_sha256": packet,
        "programs": {p: sha(runtime.executable(p).read_bytes()) for p in ["dense_net", "permutation"]},
        "files": {k: sha(v) for k, v in files.items()},
        "sources": {k: sha((ROOT/k).read_bytes()) for k in source_files()},
        "output_sha256": {}, "max_absolute_error": {}, "rounds": [],
    }
    if args.reuse:
        result["prepared_dataset"] = True
    with candle_run(args.candle, fixture) as candle:
        methods = dict(boros=train, torch=autograd, candle=candle, boros_packet=prepared,
                       torch_explicit=explicit)
        for name in NAMES:
            ns, state = methods[name]()
            require(len(state) == 8*SIZE, "wrong state size")
            if name == "boros":
                reference = np.frombuffer(state, dtype="<f8")
            params = np.frombuffer(state, dtype="<f8")
            np.testing.assert_allclose(params, reference, atol=1e-10, rtol=1e-8)
            if name == "boros_packet":
                require(sha(state) == result["output_sha256"]["boros"], "prepared result differs")
            error = float(np.max(np.abs(params-reference)))
            result["max_absolute_error"][name] = error
            result["output_sha256"][name] = sha(state)
            print(f"warm-up {name} {ns/1e6:.3f} ms, max |error| {error:.4g}", flush=True)
        for i in range(args.rounds):
            times = {}
            for name in sequence(i):
                ns, state = methods[name]()
                require(sha(state) == result["output_sha256"][name], f"{name} state changed")
                times[name] = ns
            print(f"round {i+1} {times}", flush=True)
            result["rounds"].append(times)
    report(result)
    unique_write(args.out, (json.dumps(result, indent=2, allow_nan=False)+"\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candle", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=10, choices=range(1, 11))
    parser.add_argument("--reuse", action="store_true",
                        help="prepare Boros rows before timing, as with the other frameworks")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="boros-mnist-") as temp:
        run(args, Path(temp))
